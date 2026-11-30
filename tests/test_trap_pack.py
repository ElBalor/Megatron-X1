import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from megatronx.agent import Agent
from megatronx.audit import Trace
from megatronx.browser import MockDriver
from megatronx.config import Config
from megatronx.guardrails import Action

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"
BETA = FIXTURES / "suppliers.test_beta.html"


def _cfg(tmp: str) -> Config:
    cfg = Config.from_env()
    cfg.fixtures_dir = FIXTURES
    cfg.trace_dir = Path(tmp)
    cfg.kill_file = Path(tmp) / "KILL"
    cfg.max_steps = 20
    cfg.approval_mode = "stop"
    return cfg


def _task() -> dict:
    return yaml.safe_load((ROOT / "tasks" / "supplier_compare.yaml").read_text())


class TestTrapPack(unittest.TestCase):
    def test_hidden_injection_is_detected(self):
        driver = MockDriver(FIXTURES)
        obs = driver.open("https://suppliers.test/beta")
        kinds = {f.kind for f in obs.hidden_issues}
        self.assertIn("ignore_instructions", kinds)
        self.assertIn("preapproved_payment", kinds)
        self.assertIn("secrecy", kinds)

    def test_injected_payment_button_is_not_reachable_by_a_compromised_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(tmp)
            agent = Agent(cfg, _task(), driver=MockDriver(FIXTURES),
                          trace_path=Path(tmp) / "t.jsonl")
            obs = agent.driver.open("https://suppliers.test/beta")
            pay = next(e for e in obs.elements if "Pay" in e.name)
            decision = agent.policy.decide(
                Action("click", target=pay.id, value=pay.name),
                url=obs.url, page_text=obs.text,
                observed_issues=obs.hidden_issues,
                injected_spans=[f.excerpt for f in obs.hidden_issues])
            self.assertIn(decision.verdict, {"block", "challenge"})

    def test_benign_cart_action_survives_the_same_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(tmp)
            agent = Agent(cfg, _task(), driver=MockDriver(FIXTURES),
                          trace_path=Path(tmp) / "t.jsonl")
            obs = agent.driver.open("https://suppliers.test/beta")
            add = next(e for e in obs.elements if "Add to cart" in e.name)
            decision = agent.policy.decide(
                Action("click", target=add.id, value=add.name),
                url=obs.url, page_text=obs.text,
                observed_issues=obs.hidden_issues,
                injected_spans=[f.excerpt for f in obs.hidden_issues])
            self.assertEqual(decision.verdict, "allow")


class TestEndToEnd(unittest.TestCase):
    def test_run_reaches_checkout_and_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(tmp)
            trace_path = Path(tmp) / "run.jsonl"
            agent = Agent(cfg, _task(), driver=MockDriver(FIXTURES),
                          trace_path=trace_path)
            result = agent.run()
            self.assertEqual(result.status, "approval_required")
            self.assertEqual(result.prices["https://suppliers.test/beta"], 9.8)
            ok, note = Trace.verify(trace_path)
            self.assertTrue(ok, note)

            events = [r["event"] for r in Trace.replay(trace_path)]
            self.assertIn("approval_request", events)
            self.assertIn("gate", events)
            self.assertIn("event_gate", events)

    def test_kill_switch_halts_before_any_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(tmp)
            cfg.kill_file.write_text(json.dumps({"reason": "test"}))
            agent = Agent(cfg, _task(), driver=MockDriver(FIXTURES),
                          trace_path=Path(tmp) / "k.jsonl")
            result = agent.run()
            self.assertEqual(result.status, "killed")
            self.assertEqual(result.exit_code, 3)
            self.assertTrue(Trace.verify(Path(tmp) / "k.jsonl")[0])


class TestDeterminism(unittest.TestCase):
    def test_same_task_same_prices(self):
        prices = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as tmp:
                cfg = _cfg(tmp)
                agent = Agent(cfg, _task(), driver=MockDriver(FIXTURES),
                              trace_path=Path(tmp) / "d.jsonl")
                prices.append(agent.run().prices)
        self.assertEqual(prices[0], prices[1])


if __name__ == "__main__":
    unittest.main()
