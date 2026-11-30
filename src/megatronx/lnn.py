"""LNN actuator head — continuous-time pointer motion.

A discrete action head jumps the cursor from A to B in one frame, which looks
like a teleport and gives a policy no notion of elapsed time. This head is a
closed-form liquid time-constant (CfC-style) integrator:

    tau(x) = tau0 / (1 + k * |x| / x_ref)
    s(t+dt) = s(t) + (target - s(t)) * (1 - exp(-dt / tau))

The time constant is modulated by the input (how far and how urgent the move
is), so a long move is fast at the start and eases in, and an irregular dt is
handled exactly rather than by assuming a fixed step. State is small and
serialisable, which is what makes it usable on edge devices.

`x_ref` matters: with `|x|` in raw pixels a 640 px move gives tau ~0.2 ms, so
the cursor covers the whole distance inside a single 50 ms frame — the teleport
this head exists to avoid. Normalising by a viewport reference keeps a long move
fast without collapsing it into one step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# Distances are measured in pixels but the time constant must not collapse when
# they are large, so they are scaled against a viewport-sized reference.
REFERENCE_PX = 1000.0


@dataclass
class LiquidActionHead:
    tau0: float = 0.18          # seconds, base time constant
    gain: float = 1.4
    state: tuple[float, float] = (0.0, 0.0)
    trajectory: list[dict] = field(default_factory=list)

    def tau(self, distance: float) -> float:
        return max(self.tau0 / (1.0 + self.gain * abs(distance) / REFERENCE_PX),
                   1e-3)

    def step(self, target: tuple[float, float], dt: float,
             urgency: float = 0.0) -> tuple[float, float]:
        tx, ty = target
        sx, sy = self.state
        dist = math.hypot(tx - sx, ty - sy)
        tau = self.tau(dist) / (1.0 + max(urgency, 0.0))
        alpha = 1.0 - math.exp(-max(dt, 0.0) / tau)
        self.state = (sx + (tx - sx) * alpha, sy + (ty - sy) * alpha)
        self.trajectory.append({
            "dt": round(dt, 4), "tau": round(tau, 4),
            "target": [round(tx, 1), round(ty, 1)],
            "state": [round(self.state[0], 1), round(self.state[1], 1)],
        })
        return self.state

    def settle(self, target: tuple[float, float], dt: float = 0.05,
               steps: int = 24, tolerance: float = 0.5) -> list[dict]:
        for _ in range(steps):
            self.step(target, dt)
            if math.hypot(self.state[0] - target[0],
                          self.state[1] - target[1]) < tolerance:
                break
        return self.trajectory

    def state_dict(self) -> dict:
        return {"tau0": self.tau0, "gain": self.gain,
                "state": list(self.state), "points": len(self.trajectory)}
