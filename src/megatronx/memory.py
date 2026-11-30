"""Eternal KV: the agent's diary.

Absolute tags, per-channel phase rotation, recovery by tag rather than by slot.
The tensor-level variant is MirrorDimension (`MirrorDimension/mirror_dimension.py`)
and is what a model carries inside `model.safetensors`; this is the same
mechanism at task scale, storing structured observations and decisions instead
of K/V tensors, because the planner here is served by an API rather than
attended over directly.

What is load-bearing here:
  * tags never shift, so a memory written at step 3 is still addressable at
    step 300 after the live window has long forgotten it;
  * entries self-identify, so storage order is irrelevant;
  * recovery un-rotates by the angle the entry declares, so it is exact.

This diary is for episode state only. Identity and hard rules live in the
system prompt (`policy.py`), never here.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Entry:
    tag: int
    kind: str
    payload: dict
    phase: float = 0.0
    vector: list[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


class EternalKV:
    def __init__(self, path: str | Path | None = None, channels: int = 8,
                 base: float = 10_000.0):
        self.path = Path(path) if path else None
        self.channels = channels
        self.freqs = [1.0 / (base ** (c / channels)) for c in range(channels)]
        self.entries: list[Entry] = []
        self.pos = 0
        if self.path and self.path.exists():
            self.load()

    # ------------------------------------------------------------------ write
    def append(self, kind: str, payload: dict,
               vector: list[float] | None = None) -> int:
        """Write one entry; its tag is its absolute address, forever.

        `vector`, when given, is a flat list of (real, imag) pairs (len must be
        even, at most channels pairs). It is stored rotated by the entry's own
        tag, exactly as MirrorDimension stores keys.
        """
        tag = self.pos
        self.pos += 1
        phase = tag * self.freqs[0]
        stored_vector: list[float] = []
        if vector:
            if len(vector) % 2:
                raise ValueError("vector must be (real, imag) pairs")
            stored_vector = self._rotate(vector, tag)
        self.entries.append(Entry(tag, kind, payload, phase, stored_vector))
        return tag

    def _rotate(self, vector: list[float], tag: int) -> list[float]:
        out: list[float] = []
        for c in range(len(vector) // 2):
            re_, im_ = vector[2 * c], vector[2 * c + 1]
            phi = tag * self.freqs[c % self.channels]
            cos_p, sin_p = math.cos(phi), math.sin(phi)
            out.extend([re_ * cos_p - im_ * sin_p, re_ * sin_p + im_ * cos_p])
        return out

    def _unrotate(self, vector: list[float], tag: int) -> list[float]:
        out: list[float] = []
        for c in range(len(vector) // 2):
            re_, im_ = vector[2 * c], vector[2 * c + 1]
            phi = tag * self.freqs[c % self.channels]
            cos_p, sin_p = math.cos(phi), math.sin(phi)
            out.extend([re_ * cos_p + im_ * sin_p, -re_ * sin_p + im_ * cos_p])
        return out

    def payload_vector(self, entry: Entry) -> list[float]:
        """Exact recovery: un-rotate by the angle the entry itself declares."""
        return self._unrotate(entry.vector, entry.tag) if entry.vector else []

    # ------------------------------------------------------------------- read
    def recover(self, tags: list[int]) -> list[Entry]:
        wanted = set(tags)
        found = [e for e in self.entries if e.tag in wanted]
        found.sort(key=lambda e: e.tag)          # by tag, never by slot
        return found

    def by_kind(self, kind: str) -> list[Entry]:
        return [e for e in self.entries if e.kind == kind]

    def known_urls(self) -> set[str]:
        return {e.payload.get("url", "") for e in self.by_kind("observation")}

    def latest(self, kind: str) -> Entry | None:
        hits = self.by_kind(kind)
        return hits[-1] if hits else None

    def context(self, max_entries: int = 8) -> str:
        """Compact, planner-readable digest of the most recent episode state."""
        recent = self.entries[-max_entries:]
        if not recent:
            return "(diary empty)"
        lines = [f"[tag {e.tag}] {e.kind}: {json.dumps(e.payload, default=str)[:220]}"
                 for e in recent]
        return "\n".join(lines)

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path or self.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({
            "channels": self.channels,
            "freqs": self.freqs,
            "pos": self.pos,
            "entries": [e.as_dict() for e in self.entries],
        }, indent=1), encoding="utf-8")
        return target

    def load(self, path: str | Path | None = None) -> None:
        data = json.loads(Path(path or self.path).read_text(encoding="utf-8"))
        self.channels = data.get("channels", self.channels)
        self.freqs = data.get("freqs", self.freqs)
        self.pos = data.get("pos", 0)
        self.entries = [Entry(**e) for e in data.get("entries", [])]

    def __len__(self) -> int:
        return len(self.entries)
