"""NecroGraft: put the graft on the upper blocks and gate it with lambda.

    out = (1 - lambda) * frozen_mlp(x) + lambda * graft(x)

At lambda = 0 the block is the frozen model exactly, so the first thing you do
is measure logit parity and prove it. Nothing about the body is trained; only
`graft` and `lambda` carry gradients.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .ffn import ComplexFFN


class GatedGraftBlock(nn.Module):
    """Wraps a frozen MLP. Same call signature, plus a scalar gate."""

    def __init__(self, frozen_mlp: nn.Module, hidden: int, inter: int,
                 lam_init: float = 0.0, warm_start: bool = True):
        super().__init__()
        self.frozen = frozen_mlp
        for p in self.frozen.parameters():
            p.requires_grad_(False)
        self.graft = ComplexFFN(hidden, inter)
        if warm_start:
            self.graft.init_from_mlp(frozen_mlp)
        self.lam = nn.Parameter(torch.tensor(float(lam_init)))

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        base = self.frozen(x, *args, **kwargs)
        if not torch.is_grad_enabled() and float(self.lam.detach()) == 0.0:
            return base                                    # inference fast path
        # Training must NOT short-circuit at lambda=0. `base + lam*(graft-base)`
        # is still bit-identical to `base` there (adding exact zero), but the
        # product leaves `self.lam` a gradient, so a *learned* gate can open
        # itself. The graft's own weights still get zero gradient at lam=0:
        # that is structural, and only a schedule or a learned gate fixes it.
        # The graft is fp32 (complex64 tensors); a bf16 body would otherwise be
        # promoted for the rest of the network and every later matmul would fail
        # on dtype. Compute in fp32, hand back the body's dtype.
        out = base.float() + self.lam * (self.graft(x) - base.float())
        return out.to(base.dtype)

    def is_open(self) -> bool:
        return float(self.lam.detach()) != 0.0


def _find_layers(model: nn.Module):
    for path in ("model.language_model.layers", "model.layers",
                 "language_model.layers", "model.model.layers", "layers"):
        node = model
        try:
            for part in path.split("."):
                node = getattr(node, part)
        except AttributeError:
            continue
        if isinstance(node, (nn.ModuleList, list)):
            return node
    raise AttributeError(
        "could not find a decoder layer list; pass layers explicitly")


def _infer_dims(mlp: nn.Module) -> tuple[int, int]:
    """Read the real widths off the MLP instead of trusting a hardcoded pair.
    A wrong `inter` here would build a graft that cannot be loaded later."""
    for name in ("gate_proj", "up_proj", "c_fc", "fc1"):
        lin = getattr(mlp, name, None)
        if isinstance(lin, nn.Linear):
            return lin.in_features, lin.out_features
    for mod in mlp.modules():
        if isinstance(mod, nn.Linear) and mod.weight.dim() == 2:
            return mod.in_features, mod.out_features
    raise AttributeError("cannot infer (hidden, inter) from this MLP; pass them")


def graft_upper_layers(model: nn.Module, n_layers: int = 6,
                       hidden: int | None = None, inter: int | None = None,
                       lam_init: float = 0.0, layers=None):
    """Replace the MLP of the top `n_layers` blocks with a gated graft.

    Everything already in the model is frozen first, so an accidental
    `loss.backward()` cannot touch the body. Widths are inferred from each
    block's MLP unless given explicitly.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    layers = layers if layers is not None else _find_layers(model)
    if n_layers > len(layers):
        raise ValueError(f"{n_layers} layers requested, {len(layers)} available")

    blocks = []
    for layer in list(layers)[-n_layers:]:
        if not hasattr(layer, "mlp"):
            raise AttributeError("decoder layer has no .mlp to graft")
        d_hidden, d_inter = _infer_dims(layer.mlp)
        layer.mlp = GatedGraftBlock(
            layer.mlp, hidden if hidden is not None else d_hidden,
            inter if inter is not None else d_inter, lam_init=lam_init)
        blocks.append(layer.mlp)
    # New graft modules are created on CPU (PyTorch default). Move them onto
    # the model's device (cuda on a T4, cpu elsewhere). Using the model's device
    # instead of the layer's first parameter avoids a subtle bug: after the graft
    # replaces layer.mlp, next(layer.parameters()) is the NEW graft's parameter
    # (cpu), so a per-layer move would relocate self.frozen (the original MLP,
    # on cuda) back to cpu. The model's device is stable and correct.
    device = next(model.parameters()).device
    for block in blocks:
        block.to(device)
    return blocks


def graft_summary(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = [p for p in model.parameters() if p.requires_grad]
    complex_params = [p for p in trainable if p.is_complex()]
    return {
        "params_total": total,
        "params_trainable": sum(p.numel() for p in trainable),
        "params_complex": sum(p.numel() for p in complex_params),
        "trainable_bytes_fp32": sum(p.numel() * 8 for p in complex_params)
        + sum(p.numel() * 4 for p in trainable if not p.is_complex()),
    }


@torch.no_grad()
def set_lambda(blocks, value: float) -> None:
    for block in blocks:
        block.lam.fill_(float(value))


@torch.no_grad()
def logit_parity(reference: torch.Tensor, current: torch.Tensor) -> float:
    """Max absolute difference between two logit tensors. At lambda=0 this must
    be 0.0 (bit-identical), not 'close enough'."""
    if reference.shape != current.shape:
        raise ValueError(f"shape mismatch {reference.shape} vs {current.shape}")
    return float((reference.float() - current.float()).abs().max())


@torch.no_grad()
def assert_parity(reference: torch.Tensor, current: torch.Tensor,
                  tol: float = 0.0) -> float:
    diff = logit_parity(reference, current)
    if diff > tol:
        raise AssertionError(f"lambda=0 is not the frozen model: max |dlogit| = {diff}")
    return diff
