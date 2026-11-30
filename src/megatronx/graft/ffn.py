"""Complex FFN graft and its exact real-only export.

`ComplexFFN` replaces a decoder block's MLP: two complex linears around the
NecroComplex activation, then a real bridge that turns [Re, Im] back into the
model's hidden width. The bridge is not optional — a complex activation cannot
be folded into real weights, so exporting has to keep an explicit projection.

`RealFFN` is the same computation with no complex tensors, and
`to_real_state_dict` builds it from a trained `ComplexFFN`. That is the
"necromerge": an exact algebraic export, verified numerically, not a weight
transplant into stock Qwen.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .activation import complex_activation, real_activation


class ComplexLinear(nn.Module):
    """y = W x + b with W complex, input real or complex."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.complex64))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.complex64))
        nn.init.xavier_uniform_(self.weight.real, gain=1.0)
        nn.init.zeros_(self.weight.imag)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_complex():
            x = torch.complex(x.float(), torch.zeros_like(x, dtype=torch.float32))
        return torch.matmul(x, self.weight.t()) + self.bias


def _fit(src: torch.Tensor, dst: torch.Tensor, dim: int) -> torch.Tensor:
    """Slice or zero-pad `src` along `dim` until it matches `dst`."""
    n_dst, n_src = dst.shape[dim], src.shape[dim]
    if n_src == n_dst:
        return src
    if n_src > n_dst:
        return src.narrow(dim, 0, n_dst)
    pad = list(src.shape)
    pad[dim] = n_dst - n_src
    return torch.cat([src, src.new_zeros(pad)], dim=dim)


class ComplexFFN(nn.Module):
    """The graft that replaces a frozen block's MLP."""

    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.hidden = hidden
        self.inter = inter
        self.fc1 = ComplexLinear(hidden, inter)
        self.phase = nn.Parameter(torch.zeros(inter))
        self.fc2 = ComplexLinear(inter, hidden)
        # Re/Im -> hidden. d -> 2d -> d keeps polarity; |z| would throw the
        # sign away, and the sign is the phase memory.
        self.bridge = nn.Linear(2 * hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.fc1(x)
        a = complex_activation(z, self.phase)
        h = self.fc2(a)
        return self.bridge(torch.cat([h.real, h.imag], dim=-1).float())

    @torch.no_grad()
    def init_from_mlp(self, mlp: nn.Module) -> None:
        """Warm start from the frozen MLP it replaces. Not an identity: a
        3-matrix SwiGLU cannot be expressed as a 2-matrix complex FFN, which
        is exactly why lambda starts at zero.

        The graft may be narrower or wider than the MLP it replaces (--inter),
        so every weight is fitted to the graft's width: narrower keeps the
        leading neurons of the pretrained map, wider zero-pads them, which
        starts the extra width as dead weight instead of noise.
        """
        gate, up = getattr(mlp, "gate_proj", None), getattr(mlp, "up_proj", None)
        down = getattr(mlp, "down_proj", None)
        if gate is not None and up is not None:
            src = 0.5 * (gate.weight.detach().float() + up.weight.detach().float())
            self.fc1.weight.real.copy_(_fit(src, self.fc1.weight.real, 0))
        elif gate is not None:
            self.fc1.weight.real.copy_(
                _fit(gate.weight.detach().float(), self.fc1.weight.real, 0))
        if down is not None:
            self.fc2.weight.real.copy_(
                _fit(down.weight.detach().float(), self.fc2.weight.real, 1))

    def param_count(self) -> dict[str, int]:
        cfloat = sum(p.numel() for p in self.parameters() if p.is_complex())
        real = sum(p.numel() for p in self.parameters() if not p.is_complex())
        return {"complex": cfloat, "real": real,
                "fp32_bytes": 8 * cfloat + 4 * real}


class RealFFN(nn.Module):
    """Exported form: identical function, zero complex tensors.

    `lin1` stores [Re(W); Im(W)] so one real matmul produces both halves,
    which is the block-matrix identity W = A + iB  <=>  [[A, -B], [B, A]].
    """

    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.hidden = hidden
        self.inter = inter
        self.lin1 = nn.Linear(hidden, 2 * inter, bias=True)
        self.phase = nn.Parameter(torch.zeros(inter))
        self.lin2 = nn.Linear(2 * inter, 2 * hidden, bias=True)
        self.bridge = nn.Linear(2 * hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.lin1(x.float())
        zr, zi = z[..., :self.inter], z[..., self.inter:]
        ar, ai = real_activation(zr, zi, self.phase)
        h = self.lin2(torch.cat([ar, ai], dim=-1))
        hr, hi = h[..., :self.hidden], h[..., self.hidden:]
        return self.bridge(torch.cat([hr, hi], dim=-1))


@torch.no_grad()
def to_real(ffn: ComplexFFN) -> RealFFN:
    """Build the exported module. Exact for the linear maps, and the activation
    is the same formula written in real ops."""
    real = RealFFN(ffn.hidden, ffn.inter)
    w1, b1 = ffn.fc1.weight, ffn.fc1.bias
    real.lin1.weight.copy_(torch.cat([w1.real, w1.imag], dim=0).float())
    real.lin1.bias.copy_(torch.cat([b1.real, b1.imag], dim=0).float())
    # fc2 sees a genuinely complex input, so its real form is the block matrix
    # [[A, -B], [B, A]] — a vertical stack would be wrong and silently mix the
    # real and imaginary channels.
    w2r, w2i, b2 = ffn.fc2.weight.real, ffn.fc2.weight.imag, ffn.fc2.bias
    real.lin2.weight.copy_(torch.cat([
        torch.cat([w2r, -w2i], dim=1),
        torch.cat([w2i, w2r], dim=1),
    ], dim=0).float())
    real.lin2.bias.copy_(torch.cat([b2.real, b2.imag], dim=0).float())
    real.bridge.load_state_dict(ffn.bridge.state_dict())
    real.phase.copy_(ffn.phase.float())
    return real
