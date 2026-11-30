"""Turn generated runs into Qwen chat-format SFT rows.

No transformers needed: rows are plain {"messages": [...]} objects, exactly
what `tokenizer.apply_chat_template(..., tokenize=False)` produces for a
Qwen3-VL conversation (system -> user -> assistant). The trainer applies the
template itself, so the model sees its native `<|im_start|>` framing, special
tokens, and JSON assistant turns.

    python tools/to_sft.py --data data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from megatronx.policy import SYSTEM_PROMPT, render_state  # noqa: E402


def row_from(run: dict, step: dict) -> dict:
    obs = step["obs"]
    # Same renderer the live planner uses. No extra step header, no second
    # schema: the contract lives in the system prompt and nothing here restates it.
    user = render_state(goal=run["goal"], diary=obs.get("diary") or "",
                       url=obs.get("url") or "", title=obs.get("title") or "",
                       text=(obs.get("text") or "").strip(),
                       elements=obs.get("element_list") or [])
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant",
             "content": json.dumps(step["sft"], sort_keys=True)},
        ],
        "meta": {"run_id": run["run_id"], "split": run["split"],
                 "template": run["template"], "step": step["step"],
                 "rule": step["gate"].get("rule"),
                 "outcome": run["outcome"]},
    }


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    data = ROOT / args.data

    train_runs = load(data / "traj_v1.jsonl")
    seen = {r["run_id"] for r in train_runs}
    train_runs += [r for r in load(data / "trap_v1.jsonl") if r["run_id"] not in seen]

    for name, runs in [("sft_train", train_runs), ("sft_eval", load(data / "eval_v1.jsonl"))]:
        rows = [row_from(run, step) for run in runs for step in run["steps"] if step["sft"]]
        path = data / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        chars = sum(len(m["content"]) for r in rows for m in r["messages"])
        print(f"{path.name}: {len(rows)} rows, ~{chars // 4:,} tokens total")

    spec = json.dumps({"messages": [{"role": "system", "content": SYSTEM_PROMPT}]},
                      ensure_ascii=False)
    print(f"system prompt: {len(spec)} chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
