"""Complex metabolic activation, ported from Elbalor-Neuron.

    a = r * Phi(r) * exp(i * (theta + phase_shift))

`Phi` is the standard normal CDF, so `a` is never zero for any r > 0: the unit
cannot die, which is the whole point of the architecture. Phase carries history;
magnitude carries confidence.

The backward is the hand-derived Wirtinger pair (dz and dz-bar), copied from my
`Elbalor-Neuron/necro-neuron/necro/activation.py`. PyTorch cannot autograd
`erf` over complex, so this stays a custom Function.
"""
from __future__ import annotations

import math

import torch


class NecroComplexActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, phase_shift: torch.Tensor) -> torch.Tensor:
        r = z.abs().clamp(min=1e-6)
        theta = torch.atan2(z.imag, z.real)
        phi_r = 0.5 * (1.0 + torch.erf(r / math.sqrt(2.0)))
        m = r * phi_r
        theta_out = theta + phase_shift
        a = torch.complex(m * torch.cos(theta_out), m * torch.sin(theta_out))
        ctx.save_for_backward(z, r, theta, phi_r, phase_shift, m, a)
        return a

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        z, r, theta, phi_r, phase_shift, m, a = ctx.saved_tensors
        go = grad_output

        dm_dr = phi_r + r * (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-r ** 2 / 2.0)
        da_dm = torch.exp(1j * (theta + phase_shift))
        da_dtheta = 1j * m * torch.exp(1j * (theta + phase_shift))

        dr_dz = 0.5 * (z.conj() / r)
        dr_dz_conj = 0.5 * (z / r)

        z_safe = torch.where(
            z.abs() < 1e-6,
            torch.complex(torch.full_like(z.real, 1e-6), torch.zeros_like(z.imag)),
            z,
        )
        dtheta_dz = 1.0 / (2.0j * z_safe)
        dtheta_dz_conj = -1.0 / (2.0j * z_safe.conj())

        dy_dz = da_dm * dm_dr * dr_dz + da_dtheta * dtheta_dz
        dy_dzbar = da_dm * dm_dr * dr_dz_conj + da_dtheta * dtheta_dz_conj

        grad_z = go * torch.conj(dy_dz) + torch.conj(go) * dy_dzbar

        # Phase is a real, trainable parameter. With a = m * exp(i(theta+phi)),
        # dL/dphi = -Im(conj(g) * a), reduced over the broadcast batch dims.
        grad_phase = -torch.imag(torch.conj(go) * a)
        grad_phase = grad_phase.sum_to_size(phase_shift.shape)
        return grad_z, grad_phase


def complex_activation(z: torch.Tensor, phase_shift: torch.Tensor) -> torch.Tensor:
    return NecroComplexActivation.apply(z, phase_shift)


def real_activation(zr: torch.Tensor, zi: torch.Tensor,
                    phase_shift: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Same function, written with real ops only. Used by the exported module so
    the shipped checkpoint needs no complex kernels at all."""
    r = torch.sqrt(zr * zr + zi * zi).clamp(min=1e-6)
    theta = torch.atan2(zi, zr)
    m = r * 0.5 * (1.0 + torch.erf(r / math.sqrt(2.0)))
    theta_out = theta + phase_shift
    return m * torch.cos(theta_out), m * torch.sin(theta_out)
