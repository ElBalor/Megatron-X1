from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import yaml

from .agent import Agent, KillSwitch
from .audit import Trace
from .browser import MockDriver
from .config import Config


def _load_task(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _driver(cfg: Config, args, task: dict):
    if args.mock:
        return MockDriver(cfg.fixtures_dir,
                          task.get("start") or task["sites"][0])
    from .browser import PlaywrightDriver
    return PlaywrightDriver(headless=not args.headed, timeout_ms=cfg.step_timeout_ms)


def cmd_run(args) -> int:
    cfg = Config.from_env(monitor=args.monitor, step_delay=args.step_delay)
    if args.task_dir:
        cfg.fixtures_dir = Path(args.task_dir)
    task = _load_task(args.task)

    if cfg.kill_file.exists():
        print(f"! kill switch is armed ({cfg.kill_file}). "
              f"Run `megatron arm` to clear it.", file=sys.stderr)

    agent = Agent(cfg, task, driver=_driver(cfg, args, task),
                  trace_path=args.trace, monitor=args.monitor)

    if args.kill_after:
        def _trip():
            time.sleep(args.kill_after)
            agent.kill.trigger("operator pressed the kill switch")
            print("\n!! KILL SWITCH TRIPPED", file=sys.stderr, flush=True)
        threading.Thread(target=_trip, daemon=True).start()

    print(f"Megatron-X1 · {task.get('name')} · planner="
          f"{cfg.model or 'heuristic'} · mock={args.mock}", flush=True)
    result = agent.run()

    print("\n--- RUN RESULT ---")
    print(json.dumps(result.as_dict(), indent=2))
    ok, note = Trace.verify(result.trace_path)
    print(f"trace: {result.trace_path} · chain: {note}")
    return 0 if ok and result.status in {"completed", "approval_required"} else result.exit_code or 1


def cmd_verify(args) -> int:
    ok, note = Trace.verify(args.trace)
    print(f"{note}: {args.trace}")
    if not ok:
        return 1
    for record in Trace.replay(args.trace):
        if record["event"] in {"gate", "approval_request", "run.end"}:
            print(f"  {record['seq']:>3} {record['event']:<18} "
                  f"{record.get('rule') or record.get('status') or ''}")
    return 0


def cmd_kill(args) -> int:
    cfg = Config.from_env()
    KillSwitch(cfg.kill_file).trigger(args.reason or "operator")
    print(f"kill switch armed: {cfg.kill_file}")
    return 0


def cmd_arm(args) -> int:
    cfg = Config.from_env()
    KillSwitch(cfg.kill_file).clear()
    print("kill switch cleared")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="megatron", description="Megatron-X1")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run a task")
    run.add_argument("--task", default="tasks/supplier_compare.yaml")
    run.add_argument("--mock", action="store_true",
                     help="offline fixtures, no browser, no keys")
    run.add_argument("--monitor", action="store_true", help="live step stream")
    run.add_argument("--trace", default=None)
    run.add_argument("--task-dir", default=None, help="fixtures directory")
    run.add_argument("--headed", action="store_true")
    run.add_argument("--kill-after", type=float, default=None,
                     help="trip the kill switch after N seconds (demo)")
    run.add_argument("--step-delay", type=float, default=0.0,
                     help="seconds to pause between steps (watchable demo)")
    run.set_defaults(func=cmd_run)

    verify = sub.add_parser("verify", help="verify a trace hash chain")
    verify.add_argument("trace")
    verify.set_defaults(func=cmd_verify)

    kill = sub.add_parser("kill", help="arm the kill switch")
    kill.add_argument("--reason", default="operator")
    kill.set_defaults(func=cmd_kill)

    arm = sub.add_parser("arm", help="clear the kill switch")
    arm.set_defaults(func=cmd_arm)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
