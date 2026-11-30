"""Complex-GQA attention graft: QSA in the backbone, not just in the diary.

    y = frozen_attention(x) + lambda * (complex_attention(x) - frozen_attention(x))

Same contract as the FFN graft: at `lambda = 0` the block is bit-identical to the
base, so the surgery is provable before it is trained. What the graft adds:

  * **complex GQA** — q, k and v are complex matrices over the hidden state, so
    every head can carry a phase, and kv heads are shared across query groups
    exactly as in the base model;
  * **complex RoPE** — positions rotate the amplitudes by a unit complex number
    per channel, so the overlap between two positions depends on their *relative*
    phase;
  * **Born weights, no softmax** — ``w_ij = |<q_i|k_j>|^2 / sum_j |<q_i|k_j>|^2``.
    Amplitudes squared are already a probability distribution; the readout is a
    normalisation, not an exponential.

Why no softmax matters for masking: softmax needs ``-inf`` to give a zero weight,
and ``-inf`` times a 0 score is NaN. With Born weights a masked-out position gets
score 0, which is exactly probability 0. Causality is arithmetic, not a special
case.

Readout: v is complex too, so the attention output is complex; a real bridge maps
``[Re, Im]`` back to the hidden width. That bridge is mandatory — no real matrix
can fold a coherent superposition, which is the point.
"""
from __future__ import annotations

import inspect
import math

import torch
import torch.nn as nn

from .ffn import ComplexLinear


def rope_angles(positions: torch.Tensor, head_dim: int,
                base: float = 1e6) -> torch.Tensor:
    """Per-channel rotation angle, shape (..., T, head_dim).

    One frequency per complex channel: `omega_c = base ** (-c / head_dim)`, the
    same shape of schedule Eternal KV uses at diary scale.
    """
    c = torch.arange(head_dim, dtype=torch.float32, device=positions.device)
    omega = base ** (-c / head_dim)
    return positions.float().unsqueeze(-1) * omega


def apply_complex_rope(z: torch.Tensor, positions: torch.Tensor,
                       base: float = 1e6) -> torch.Tensor:
    """Multiply each amplitude by exp(i * pos * omega_c)."""
    angle = rope_angles(positions, z.shape[-1], base)
    rot = torch.polar(torch.ones_like(angle), angle)
    return z * rot.unsqueeze(1) if z.dim() == 4 else z * rot


def born_attention(scores: torch.Tensor, mask: torch.Tensor | None = None
                   ) -> torch.Tensor:
    """Normalise non-negative scores along the last axis. No softmax."""
    if mask is not None:
        scores = scores.masked_fill(mask, 0.0)
    total = scores.sum(dim=-1, keepdim=True)
    allowed = torch.ones_like(scores) if mask is None else (~mask).to(scores.dtype)
    uniform = allowed / allowed.sum(dim=-1, keepdim=True).clamp_min(1.0)
    # Nothing measurable (all candidates orthogonal, or all masked): uniform over
    # what was allowed. Inventing a peak here would be a lie about the data.
    return torch.where(total > 0, scores / total.clamp_min(1e-30), uniform)


class ComplexGQA(nn.Module):
    """Grouped-query attention with complex q/k/v and Born-rule weights."""

    def __init__(self, hidden: int, n_heads: int, n_kv_heads: int,
                 head_dim: int, rope_base: float = 1e6):
        super().__init__()
        self.hidden, self.n_heads = hidden, n_heads
        self.n_kv_heads, self.head_dim = n_kv_heads, head_dim
        self.rope_base = rope_base
        self.q_proj = ComplexLinear(hidden, n_heads * head_dim)
        self.k_proj = ComplexLinear(hidden, n_kv_heads * head_dim)
        self.v_proj = ComplexLinear(hidden, n_kv_heads * head_dim)
        self.bridge = nn.Linear(2 * n_heads * head_dim, hidden)

    def _heads(self, z: torch.Tensor, heads: int) -> torch.Tensor:
        b, t, _ = z.shape
        return z.view(b, t, heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, T, hidden real). mask: (B, 1|H, T, T) bool, True = blocked."""
        b, t, _ = x.shape
        if not x.is_complex():
            x = torch.complex(x.float(), torch.zeros_like(x, dtype=torch.float32))
        if positions is None:
            positions = torch.arange(t, device=x.device).expand(b, t)

        q = self._heads(self.q_proj(x), self.n_heads)
        k = self._heads(self.k_proj(x), self.n_kv_heads)
        v = self._heads(self.v_proj(x), self.n_kv_heads)
        q = apply_complex_rope(q, positions, self.rope_base)
        k = apply_complex_rope(k, positions, self.rope_base)

        # GQA: repeat each kv head across its query group.
        group = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)

        sim = torch.einsum("bhqd,bhkd->bhqk", q.conj(), k)
        scores = sim.abs().pow(2) * (1.0 / math.sqrt(self.head_dim))
        w = born_attention(scores, mask)
        out = torch.einsum("bhqk,bhkd->bhqd", w.to(v.dtype), v)

        out = out.transpose(1, 2).reshape(b, t, self.n_heads * self.head_dim)
        return self.bridge(torch.cat([out.real, out.imag], dim=-1).float())


def _attn_dims(attn: nn.Module, hidden: int,
               cfg: object | None = None) -> tuple[int, int, int]:
    """Read the attention geometry wherever this architecture happens to keep it.

    Qwen3-VL keeps heads only on its config (nested under text_config) and does
    not always expose head_dim on the module, so attribute guessing alone is not
    enough — the config is the authority, the module shapes are the fallback.
    """
    sources = [attn, getattr(attn, "config", None), cfg,
               getattr(cfg, "text_config", None)]

    def pick(names):
        for src in sources:
            for name in names:
                val = getattr(src, name, None) if src is not None else None
                if val:
                    return int(val)
        return None

    heads = pick(("num_heads", "n_heads", "num_attention_heads"))
    kv = pick(("num_key_value_heads", "n_kv_heads", "num_kv_heads")) or heads
    head_dim = pick(("head_dim", "attention_head_dim"))
    if head_dim is None:
        for name, div in (("q_proj", heads), ("k_proj", kv)):
            out = getattr(getattr(attn, name, None), "out_features", None)
            if out and div:
                head_dim = int(out) // div
                break
    if head_dim is None and heads and hidden:
        head_dim = hidden // heads
    if not (heads and kv and head_dim):
        raise AttributeError(
            f"cannot infer attention geometry from {type(attn).__name__}; "
            "pass hidden_size/num_heads/num_key_value_heads/head_dim explicitly")
    return heads, kv, head_dim


class GatedAttentionGraft(nn.Module):
    """Wraps a frozen attention module with the same call signature."""

    def __init__(self, frozen_attn: nn.Module, hidden: int, n_heads: int,
                 n_kv_heads: int, head_dim: int, lam_init: float = 0.0,
                 rope_base: float = 1e6):
        super().__init__()
        self.frozen = frozen_attn
        for p in self.frozen.parameters():
            p.requires_grad_(False)
        self.graft = ComplexGQA(hidden, n_heads, n_kv_heads, head_dim,
                                rope_base=rope_base)
        self.lam = nn.Parameter(torch.tensor(float(lam_init)))
        # Attention forward signatures differ across architectures (Qwen3-VL
        # takes position_embeddings, not position_ids). Pass only the names the
        # wrapped module actually declares; None means it takes **kwargs.
        try:
            params = inspect.signature(self.frozen.forward).parameters
        except (TypeError, ValueError):
            params = {}
        self._accepts = (None if not params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            else set(params))

    def _call_frozen(self, hidden_states, attention_mask, position_ids, kwargs):
        call = {"attention_mask": attention_mask, "position_ids": position_ids,
                "use_cache": False, **kwargs}
        if self._accepts is not None:
            call = {k: v for k, v in call.items() if k in self._accepts}
        return self.frozen(hidden_states, **call)

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, use_cache=False, **kwargs):
        if past_key_value is not None:
            # The graft reads the whole sequence; a KV cache would hide history
            # from it and silently change the model mid-generation.
            raise NotImplementedError(
                "attention graft requires a full-sequence forward (use_cache=False)")
        base = self._call_frozen(hidden_states, attention_mask, position_ids,
                                 kwargs)
        is_tuple = isinstance(base, tuple)
        base_t = base[0] if is_tuple else base
        if not torch.is_grad_enabled() and float(self.lam.detach()) == 0.0:
            return base
        mask = _block_mask(attention_mask, hidden_states.shape[1],
                           hidden_states.device)
        pos = _positions(position_ids, hidden_states.shape[0],
                         hidden_states.shape[1], hidden_states.device)
        out = base_t.float() + self.lam * (
            self.graft(hidden_states, pos, mask) - base_t.float())
        out = out.to(base_t.dtype)
        return (out,) + tuple(base[1:]) if is_tuple else out

    def is_open(self) -> bool:
        return float(self.lam.detach()) != 0.0


def _block_mask(attention_mask, t: int, device) -> torch.Tensor:
    """Causal mask ORed with the caller's padding mask. True = blocked.

    Zero probability is the whole mechanism: no `-inf` is added anywhere, so
    blocked positions contribute nothing and NaN cannot appear.
    """
    causal = torch.ones(t, t, dtype=torch.bool, device=device).triu(1)
    causal = causal.view(1, 1, t, t)
    if attention_mask is None:
        return causal
    pad = attention_mask
    if pad.dtype.is_floating_point:
        pad = pad < 0                       # additive masks block at -inf
    else:
        pad = pad == 0
    if pad.dim() == 2:
        pad = pad[:, None, None, :]         # (B, T) padding mask
    elif pad.dim() == 3:
        pad = pad[:, None]                  # (B, T, T)
    return causal | pad


def _positions(position_ids, b: int, t: int, device) -> torch.Tensor:
    if position_ids is None:
        return torch.arange(t, device=device).expand(b, t)
    pos = position_ids
    if pos.dim() == 3:                      # mrope: (3, B, T) or (B, 3, T)
        pos = pos[0] if pos.shape[0] == 3 else pos[:, 0]
    if pos.dim() == 1:
        return pos.unsqueeze(0).expand(b, t)
    return pos[:1].expand(b, t) if pos.shape[0] == 1 else pos


def graft_attention_upper_layers(model: nn.Module, n_layers: int = 6,
                                 hidden: int | None = None,
                                 n_heads: int | None = None,
                                 n_kv_heads: int | None = None,
                                 head_dim: int | None = None,
                                 lam_init: float = 0.0, layers=None):
    """Replace `self_attn` of the top `n_layers` blocks with the gated graft."""
    from .attach import _find_layers

    # Freeze ONLY what this function wraps. A global freeze here would also
    # freeze an FFN graft attached earlier, which trains nothing and looks
    # exactly like a model that will not learn.
    layers = layers if layers is not None else _find_layers(model)
    if n_layers > len(layers):
        raise ValueError(f"{n_layers} layers requested, {len(layers)} available")

    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None)
    # Qwen3-VL's conditional-generation config keeps the language model's
    # geometry under text_config; the top level may not carry hidden_size.
    d_hidden = (hidden or getattr(cfg, "hidden_size", None)
                or getattr(text_cfg, "hidden_size", None))
    # Qwen3-VL uses rope_theta 5e6, not the usual 1e4/1e6. The graft's RoPE is
    # its own, but matching the base's frequency scale keeps the phase geometry
    # in the same range as the positions the body was trained on.
    rope_base = 1e6
    for node in (cfg, getattr(cfg, "text_config", None)):
        if node is not None and getattr(node, "rope_theta", None):
            rope_base = float(node.rope_theta)
            break
    blocks = []
    for layer in list(layers)[-n_layers:]:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            raise AttributeError("decoder layer has no .self_attn to graft")
        h_heads, h_kv, h_dim = _attn_dims(attn, d_hidden, cfg)
        layer.self_attn = GatedAttentionGraft(
            attn,
            d_hidden or _infer_hidden_from(attn, h_heads, h_dim) or h_heads * h_dim,
            n_heads or h_heads, n_kv_heads or h_kv,
            head_dim or h_dim, lam_init=lam_init, rope_base=rope_base)
        blocks.append(layer.self_attn)
    # New graft modules are created on CPU (PyTorch default). Move them onto
    # the model's device (cuda on a T4, cpu elsewhere). Using the model's device
    # instead of the layer's first parameter avoids a subtle bug: after the graft
    # replaces layer.self_attn, next(layer.parameters()) is the NEW graft's
    # parameter (cpu), so a per-layer move would relocate self.frozen (the
    # original attention, on cuda) back to cpu. The model's device is stable and
    # correct.
    device = next(model.parameters()).device
    for blk in blocks:
        blk.to(device)
    return blocks


def _infer_hidden_from(attn: nn.Module, heads: int, head_dim: int) -> int | None:
    q = getattr(attn, "q_proj", None)
    in_features = getattr(q, "in_features", None)
    return int(in_features) if in_features else None
