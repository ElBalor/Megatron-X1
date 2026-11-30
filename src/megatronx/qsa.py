"""QSA — Quantum Self-Attention over the Eternal KV diary.

Why this module is tiny and dependency-free: the diary is text plus short
vectors, so the attention that reads it does not need a GPU. The *mechanism* is
the one a model would run at tensor scale, and it is worth stating exactly what
that mechanism is, because "quantum" is doing real work here:

  * an entry is not a real vector, it is a complex **amplitude** vector
    z_j in C^(d/2), stored rotated by its absolute tag (see `EternalKV`);
  * a query is rotated by its own tag, so the overlap carries the phase
    difference (t_j - t) per channel — the same relative-position trick as RoPE,
    but in amplitude space;
  * the attention weight is the **Born rule**, w_j proportional to
    |<q|z_j>|^2. This is not a real inner product: the cross terms between
    channels survive, so two entries can interfere (constructively or
    destructively) instead of merely scoring high or low;
  * the readout is a **superposition**, sum_j w_j z_j, not a weighted mean of
    features.

`|<q|z>|^2 / (||q||^2 ||z||^2)` lies in [0, 1] by Cauchy-Schwarz, so the score is
a genuine amplitude-space similarity; normalising the scores *is* the readout
(see `born_weights`). There is no softmax and no temperature anywhere in QSA.

What this is NOT: a replacement for Qwen's self-attention. Retrofitting complex
attention onto pretrained weights is gated-delta work (see `graft/`), and
`AGENT.md` keeps that claim separate.
"""
from __future__ import annotations

import cmath
import math

from .memory import EternalKV, Entry


def to_amps(vector: list[float]) -> list[complex]:
    """Flat (real, imag) pairs -> complex amplitudes."""
    if len(vector) % 2:
        raise ValueError("vector must be (real, imag) pairs")
    return [complex(vector[2 * c], vector[2 * c + 1]) for c in range(len(vector) // 2)]


def to_pairs(amps: list[complex]) -> list[float]:
    out: list[float] = []
    for a in amps:
        out.extend([a.real, a.imag])
    return out


def rotate(amps: list[complex], tag: int, freqs: list[float]) -> list[complex]:
    """Rotate by the absolute tag, one frequency per channel.

    Sign convention matches `EternalKV._rotate`, so QSA and the diary agree on
    what a stored vector means.
    """
    return [a * cmath.exp(1j * tag * freqs[c % len(freqs)])
            for c, a in enumerate(amps)]


def overlap(q: list[complex], z: list[complex]) -> complex:
    """<q|z> = sum conj(q_i) z_i — the amplitude, phase included."""
    return sum((qc.conjugate() * zc for qc, zc in zip(q, z)), 0j)


def born_score(q: list[complex], z: list[complex]) -> float:
    """|<q|z>|^2 / (||q||^2 ||z||^2), in [0, 1]."""
    nq = sum(abs(a) ** 2 for a in q)
    nz = sum(abs(a) ** 2 for a in z)
    if nq <= 0.0 or nz <= 0.0:
        return 0.0
    return min(1.0, abs(overlap(q, z)) ** 2 / (nq * nz))


def born_weights(scores: list[float]) -> list[float]:
    """Normalise Born scores into a distribution: w_j = s_j / sum_k s_k.

    No exponential and no temperature, deliberately. |<q|z>|^2 is already the
    probability of measuring that state, so dividing by the total is the whole
    calculation — a softmax here would be a second, invented distribution on top
    of the one the amplitudes already define.

    If every candidate is orthogonal the total is 0 and the measurement carries
    no information; the honest answer is uniform, not a peak at whichever score
    happened to be largest in floating point.
    """
    if not scores:
        return []
    total = sum(scores)
    if total <= 0.0:
        return [1.0 / len(scores)] * len(scores)
    return [s / total for s in scores]


class QSA:
    """Born-rule attention over `EternalKV` entries that carry vectors."""

    def __init__(self, kv: EternalKV, positional: bool = True):
        """`positional=False` turns the tag phase off entirely.

        With it on, the score mixes meaning and recency, so a fresh but
        irrelevant entry can outrank an old but exactly matching one. Turn it
        off when you want a pure semantic lookup; the two modes are asserted
        apart in `tests/test_qsa.py`.
        """
        self.kv = kv
        self.positional = positional

    # -------------------------------------------------------------- selection
    def candidates(self, kind: str | None = None,
                   tags: list[int] | None = None) -> list[Entry]:
        wanted = set(tags) if tags is not None else None
        out = []
        for e in self.kv.entries:
            if not e.vector:
                continue
            if kind is not None and e.kind != kind:
                continue
            if wanted is not None and e.tag not in wanted:
                continue
            out.append(e)
        return out

    # --------------------------------------------------------------- scoring
    def scores(self, query: list[float], query_tag: int | None = None,
               kind: str | None = None, tags: list[int] | None = None
               ) -> list[tuple[Entry, float]]:
        """Born weight (unnormalised) of every candidate, best first.

        `query` is flat (real, imag) pairs; `query_tag` defaults to the newest
        diary position, i.e. "what does the agent want to remember *now*".
        """
        q = to_amps(query)
        tag = self.kv.pos if query_tag is None else query_tag
        q_rot = rotate(q, tag, self.kv.freqs) if self.positional else q
        scored = []
        for e in self.candidates(kind, tags):
            # stored vector is already tag-rotated; semantic mode compares
            # un-rotated payloads so phase cannot bias the result.
            z = to_amps(e.vector if self.positional else self.kv.payload_vector(e))
            scored.append((e, born_score(q_rot, z)))
        scored.sort(key=lambda pair: (-pair[1], pair[0].tag))
        return scored

    def weights(self, query: list[float], query_tag: int | None = None,
                kind: str | None = None, tags: list[int] | None = None
                ) -> list[tuple[Entry, float]]:
        """Born scores normalised into the measurement distribution."""
        scored = self.scores(query, query_tag, kind, tags)
        return [(e, w) for (e, _), w in zip(scored, born_weights([s for _, s in scored]))]

    def superpose(self, query: list[float], k: int = 5,
                  query_tag: int | None = None, kind: str | None = None,
                  tags: list[int] | None = None) -> list[complex]:
        """sum_j w_j z_j over the top-k — the retrieved state, still complex.

        Phases add here; a weighted mean of real features would lose them.
        """
        picked = self.weights(query, query_tag, kind, tags)[:max(1, k)]
        if not picked:
            return []
        dim = len(to_amps(picked[0][0].vector))
        acc = [0j] * dim
        for entry, w in picked:
            for c, a in enumerate(to_amps(entry.vector)):
                if c < dim:
                    acc[c] += w * a
        return acc

    # ---------------------------------------------------------------- reading
    def recall(self, query: list[float], k: int = 5,
               query_tag: int | None = None, kind: str | None = None,
               tags: list[int] | None = None) -> list[Entry]:
        return [e for e, _ in self.weights(query, query_tag, kind, tags)[:max(1, k)]]

    def digest(self, query: list[float], k: int = 5,
               query_tag: int | None = None, kind: str | None = None) -> str:
        """Planner-readable retrieval: entry, tag, Born weight."""
        picked = self.weights(query, query_tag, kind)[:max(1, k)]
        if not picked:
            return "(qsa: nothing remembered)"
        return "\n".join(
            f"[tag {e.tag}] {e.kind} w={w:.4f}: {str(e.payload)[:200]}"
            for e, w in picked)

    def digest_latest(self, k: int = 5) -> str:
        """Retrieve using the most recent vector the diary holds."""
        vecs = [e for e in self.kv.entries if e.vector]
        if not vecs:
            return "(qsa: nothing remembered)"
        return self.digest(vecs[-1].vector, k=k, query_tag=vecs[-1].tag)
