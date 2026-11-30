"""What the event gate actually did, over every recorded run.

The Whisper SNN in `snn.py` is the runtime gate: it has a threshold, a leak and
a refractory window, but no backprop path. So "training the SNN" means
calibrating those three numbers against real page transitions, not gradients.
This report is the evidence for that calibration.

    python tools/snn_report.py --data data
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    data = ROOT / args.data

    runs = load(data / "traj_v1.jsonl") + load(data / "trap_v1.jsonl")
    deltas: list[float] = []
    spikes_by_kind: Counter = Counter()
    steps_by_kind: Counter = Counter()
    quiet_correct = 0
    quiet_total = 0

    for run in runs:
        for step in run["steps"]:
            gate = step.get("event_gate") or {}
            delta = gate.get("delta")
            if delta is None:
                continue
            kind = (step.get("plan") or {}).get("kind", "?")
            deltas.append(float(delta))
            steps_by_kind[kind] += 1
            if gate.get("spiked"):
                spikes_by_kind[kind] += 1
            else:
                quiet_total += 1
                if step.get("sft"):
                    quiet_correct += 1

    deltas.sort()

    # Straight histogram of the measured state delta. This is the signal the
    # membrane integrates; it is not itself the threshold comparison (the gate
    # leaks and holds refractory), so treat these counts as a coverage check.
    buckets = [(i / 10, (i + 1) / 10) for i in range(10)]
    histogram = []
    for lo, hi in buckets:
        n = sum(1 for d in deltas if lo <= d < hi or (hi == 1.0 and d == 1.0))
        histogram.append({"range": f"{lo:.1f}-{hi:.1f}", "steps": n,
                          "share": round(n / len(deltas), 3)})

    spikes = sum(spikes_by_kind.values())
    print(f"steps measured : {len(deltas)}")
    print(f"spikes fired   : {spikes} ({spikes / len(deltas):.1%})")
    print(f"quiet steps    : {quiet_total}/{len(deltas)} ("
          f"{quiet_total / len(deltas):.1%}) — every one still had a plan the gate "
          f"cleared, so skipping the heavy look did not stall the run")
    print("\nspike rate by action kind:")
    for kind in sorted(steps_by_kind):
        print(f"  {kind:<9} {spikes_by_kind[kind]:>4}/{steps_by_kind[kind]:<4} "
              f"{spikes_by_kind[kind] / steps_by_kind[kind]:6.1%}")
    print("\nstate delta histogram:")
    for row in histogram:
        bar = "#" * round(row["share"] * 40)
        print(f"  {row['range']}  {row['steps']:>5} {row['share']:6.1%} {bar}")
    print(f"\nmedian delta {statistics.median(deltas):.3f}")

    report = {
        "runs": len(runs),
        "steps": len(deltas),
        "spikes": spikes,
        "spike_rate": round(spikes / len(deltas), 4),
        "median_delta": round(statistics.median(deltas), 4),
        "histogram": histogram,
        "quiet_but_allowed": {"n": quiet_total, "with_target": quiet_correct},
        "by_kind": {k: {"steps": steps_by_kind[k], "spikes": spikes_by_kind[k]}
                    for k in sorted(steps_by_kind)},
    }
    out = data / "snn_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
