"""Persist graft tensors, and only graft tensors.

The frozen 4B body is not ours to ship: `graft.pt` holds the trainable tensors
from each gated block, keyed by block index, plus a JSON sidecar describing the
surgery (which base, how many layers, how open the gate is). Rebuilding is
deterministic: load the same base, graft the same number of upper MLPs, then copy
these tensors in.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch


def graft_state(blocks, attn_blocks=()) -> dict[str, torch.Tensor]:
    """Trainable tensors only — `requires_grad` is the filter, so a frozen MLP
    accidentally caught in `state_dict()` can never balloon the file."""
    state: dict[str, torch.Tensor] = {}
    for prefix, group in (("block", blocks), ("attn", attn_blocks)):
        for i, block in enumerate(group):
            for name, p in block.named_parameters():
                if p.requires_grad:
                    state[f"{prefix}{i}.{name}"] = p.detach().cpu()
    return state


def save_graft(blocks, out: Path | str, meta: dict, attn_blocks=()) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state = graft_state(blocks, attn_blocks)
    torch.save(state, out / "graft.pt")
    (out / "graft_config.json").write_text(json.dumps(meta, indent=1),
                                           encoding="utf-8")
    return out


def load_graft(blocks, path: Path | str,
               attn_blocks=()) -> dict[str, torch.Tensor]:
    """Refuse anything that does not line up exactly.

    A silently partial load is worse than a crash here: the server would answer
    with a half-random graft and no error anywhere.
    """
    state = torch.load(Path(path) / "graft.pt", map_location="cpu",
                       weights_only=True)
    for prefix, group in (("block", blocks), ("attn", attn_blocks)):
        for i, block in enumerate(group):
            key = f"{prefix}{i}."
            own = {k[len(key):]: v for k, v in state.items() if k.startswith(key)}
            if not own:
                raise RuntimeError(f"no {prefix} graft tensors for layer {i} in {path}")
            # The frozen module is part of the block's state_dict but comes from
            # the base checkpoint, so "required" means the trainable keys only.
            required = {n for n, p in block.named_parameters() if p.requires_grad}
            missing = required - set(own)
            if missing:
                raise RuntimeError(f"missing {prefix} keys at layer {i}: {sorted(missing)}")
            missing_keys, unexpected = block.load_state_dict(own, strict=False)
            known = {n for n, _ in block.named_parameters()}
            if set(unexpected) - known:
                raise RuntimeError(f"unexpected {prefix} keys at layer {i}: {unexpected}")
            del missing_keys  # frozen base tensors, by design
            # Move the freshly loaded graft tensors onto the block's device so
            # the graft lives where the model lives (cuda on a T4, cpu elsewhere).
            # graft_state always saves cpu for portability; the load is where we
            # place them.
            device = next(block.parameters()).device
            for name, p in block.named_parameters():
                if p.requires_grad and p.data.device != device:
                    p.data = p.data.to(device)
    return state
