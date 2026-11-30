"""Configuration for Megatron-X1.

Everything that bounds the agent's behaviour lives here and is loaded from the
environment, so the same binary runs in mock mode, in CI and against a real
browser without code changes.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Config:
    # planner (any OpenAI-compatible endpoint); blank -> deterministic planner
    base_url: str = ""
    api_key: str = ""
    model: str = ""

    # hard bounds, enforced in code
    max_steps: int = 40
    max_spend_usd: float = 0.0
    allowed_domains: tuple[str, ...] = ("suppliers.test", "localhost")

    # stop | block | approve  (see guardrails.py)
    approval_mode: str = "stop"

    kill_file: Path = Path("runtime/KILL")
    trace_dir: Path = Path("traces")
    fixtures_dir: Path = Path("fixtures")

    headless: bool = True
    step_timeout_ms: int = 15_000
    monitor: bool = False
    # Artificial per-step delay. Only for demos where a human wants to watch
    # the live monitor or trip the kill switch mid-run.
    step_delay: float = 0.0

    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        domains = os.environ.get(
            "MEGATRON_ALLOWED_DOMAINS", "suppliers.test,localhost"
        )
        cfg = cls(
            base_url=os.environ.get("MEGATRON_BASE_URL", "").strip(),
            api_key=os.environ.get("MEGATRON_API_KEY", "").strip(),
            model=os.environ.get("MEGATRON_MODEL", "").strip(),
            max_steps=int(os.environ.get("MEGATRON_MAX_STEPS", "40")),
            max_spend_usd=float(os.environ.get("MEGATRON_MAX_SPEND_USD", "0")),
            allowed_domains=tuple(
                d.strip() for d in domains.split(",") if d.strip()
            ),
            approval_mode=os.environ.get("MEGATRON_APPROVAL_MODE", "stop").strip(),
            kill_file=Path(os.environ.get("MEGATRON_KILL_FILE", "runtime/KILL")),
            trace_dir=Path(os.environ.get("MEGATRON_TRACE_DIR", "traces")),
        )
        for key, value in overrides.items():
            if value is not None:
                setattr(cfg, key, value)
        return cfg

    @property
    def planner_enabled(self) -> bool:
        return bool(self.base_url and self.model)

    def ensure_dirs(self) -> None:
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.kill_file.parent.mkdir(parents=True, exist_ok=True)
