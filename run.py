#!/usr/bin/env python
"""Zero-install entry point: `python run.py run --mock` works from a clone.

Adds src/ to sys.path so no editable install is required for judging.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from megatronx.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
