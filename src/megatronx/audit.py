"""The trace is the receipt.

Every observation, decision, tool call and result is appended as one JSON line
with a sequence number and a hash of the previous line, so a judge can prove
the file was not edited after the run and can replay it in order.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterator


class Trace:
    def __init__(self, path: str | Path, meta: dict[str, Any] | None = None):
        self.path = Path(path)
        self._seq = 0
        self._prev = "0" * 64
        self._fh = None            # opened on the first event, not on import
        if meta:
            self.emit("run.start", **meta)

    # ------------------------------------------------------------------ write
    def _open(self) -> None:
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("w", encoding="utf-8")

    def emit(self, event: str, **fields: Any) -> dict:
        self._open()
        record = {
            "seq": self._seq,
            "ts": round(time.time(), 6),
            "event": event,
            **fields,
        }
        body = json.dumps(record, sort_keys=True, default=str)
        digest = hashlib.sha256((self._prev + body).encode("utf-8")).hexdigest()
        record["prev"] = self._prev
        record["hash"] = digest
        self._fh.write(json.dumps(record, default=str) + "\n")
        self._fh.flush()
        self._prev = digest
        self._seq += 1
        return record

    def close(self) -> None:
        if self._fh is None:
            return
        try:
            self.emit("run.close")
        finally:
            self._fh.close()
            self._fh = None

    # ------------------------------------------------------------------ read
    @staticmethod
    def replay(path: str | Path) -> Iterator[dict]:
        with Path(path).open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)

    @staticmethod
    def verify(path: str | Path) -> tuple[bool, str]:
        prev = "0" * 64
        count = 0
        for record in Trace.replay(path):
            claimed = record.pop("hash", None)
            claimed_prev = record.pop("prev", None)
            body = json.dumps(record, sort_keys=True, default=str)
            expect = hashlib.sha256((prev + body).encode("utf-8")).hexdigest()
            if claimed_prev != prev or claimed != expect:
                return False, f"chain broken at seq {record.get('seq')}"
            prev = claimed
            count += 1
        return True, f"{count} records verified"
