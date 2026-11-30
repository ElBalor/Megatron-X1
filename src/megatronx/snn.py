"""Whisper SNN — the event gate beside the eyes.

A browser agent that re-screenshots and re-encodes on every tick burns compute
on frames that did not change. This gate watches a cheap state signature and
emits a spike only when the page meaningfully changed, with a refractory period
so one transition does not produce a burst of redundant vision passes.

The surrogate-LIF neuron, its surrogate gradient and STDP live in
`experiments/02_event_snn_classifier/model.py` (trained on N-MNIST). This is the
runtime gate that consumes that idea: leaky integration over the state delta,
spike when the membrane crosses threshold, refractory hold afterwards.
"""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class Spike:
    spiked: bool
    delta: float
    membrane: float
    dt_ms: float
    rate_hz: float

    def as_dict(self) -> dict:
        return {"spiked": self.spiked, "delta": round(self.delta, 5),
                "membrane": round(self.membrane, 4),
                "dt_ms": round(self.dt_ms, 1),
                "rate_hz": round(self.rate_hz, 2)}


def signature(*parts: object) -> str:
    """Cheap state signature: visible text length, element count, url, title.
    In Playwright mode this is built from the accessibility snapshot."""
    return "|".join(str(p)[:80] for p in parts)


def _token_set(text: str) -> set[str]:
    return {t for t in text.replace("|", " ").split() if t}


class WhisperSNN:
    def __init__(self, threshold: float = 0.08, leak: float = 0.55,
                 refractory_ms: float = 30.0):
        self.threshold = threshold
        self.leak = leak
        self.refractory_ms = refractory_ms
        self.membrane = 0.0
        self.last_sig: str | None = None
        self.last_spike_at: float | None = None
        self.last_seen_at: float | None = None
        self.spikes = 0
        self.ticks = 0
        self._t0 = time.perf_counter()

    def observe(self, sig: str) -> Spike:
        now = time.perf_counter()
        self.ticks += 1
        dt_ms = 0.0 if self.last_seen_at is None else (now - self.last_seen_at) * 1000.0
        self.last_seen_at = now

        if self.last_sig is None:
            delta = 1.0
        else:
            a, b = _token_set(self.last_sig), _token_set(sig)
            union = a | b
            delta = 0.0 if not union else len(a ^ b) / len(union)

        self.membrane = self.leak * self.membrane + delta
        refractory_ok = (
            self.last_spike_at is None
            or (now - self.last_spike_at) * 1000.0 >= self.refractory_ms
        )
        spiked = self.membrane >= self.threshold and refractory_ok
        if spiked:
            self.spikes += 1
            self.membrane = 0.0
            self.last_spike_at = now
        self.last_sig = sig

        elapsed = max(now - self._t0, 1e-6)
        return Spike(spiked=spiked, delta=delta, membrane=self.membrane,
                     dt_ms=dt_ms, rate_hz=self.spikes / elapsed)

    def stats(self) -> dict:
        return {"ticks": self.ticks, "spikes": self.spikes,
                "spike_rate": round(self.spikes / max(self.ticks, 1), 3),
                "threshold": self.threshold,
                "refractory_ms": self.refractory_ms}
