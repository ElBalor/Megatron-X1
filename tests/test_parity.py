"""Train/serve parity: a row you train on must be a prompt you can serve,
and an action you emit must be one the runtime can parse."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from megatronx.policy import SYSTEM_PROMPT, parse_action, render_state

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class RenderTest(unittest.TestCase):
    def test_state_contains_every_block_the_planner_sees(self):
        text = render_state(
            goal="compare suppliers", diary="[1] alpha $12.40",
            url="https://suppliers.test/site0", title="Alpha Industrial",
            text="Alpha $12.40",
            elements=[{"id": "e1", "role": "button", "name": "Add to cart"}])
        for needle in ("GOAL: compare suppliers", "DIARY:", "PAGE:", "URL:",
                       "TITLE:", "TEXT:", "ELEMENTS:", "[e1] button: Add to cart"):
            self.assertIn(needle, text)

    def test_render_is_stable(self):
        kwargs = dict(goal="g", diary="d", url="u", title="t", text="x")
        self.assertEqual(render_state(**kwargs), render_state(**kwargs))


class ParseTest(unittest.TestCase):
    def test_canonical_action_round_trips(self):
        action = {"action": "click", "target": "e1", "value": "", "why": "add"}
        parsed = parse_action(json.dumps(action))
        self.assertEqual(parsed, action)

    def test_fences_and_legacy_kind_are_tolerated(self):
        parsed = parse_action('```json\n{"kind": "halt", "why": "spend"}\n```')
        self.assertEqual(parsed["action"], "halt")
        self.assertEqual(parsed["target"], "")

    def test_garbage_returns_none_so_the_heuristic_takes_over(self):
        for bad in ("", "I will click the button", "[1,2,3]", '{"target": "e1"}'):
            self.assertIsNone(parse_action(bad), bad)


class DatasetParityTest(unittest.TestCase):
    def setUp(self):
        path = DATA / "sft_train.jsonl"
        if not path.exists():
            self.skipTest("run tools/to_sft.py first")
        self.rows = [json.loads(line) for line in
                     path.read_text(encoding="utf-8").splitlines() if line]

    def test_system_turn_is_the_runtime_prompt(self):
        for row in self.rows[:50]:
            self.assertEqual(row["messages"][0]["content"], SYSTEM_PROMPT)

    def test_every_target_is_parseable_and_canonical(self):
        for row in self.rows:
            parsed = parse_action(row["messages"][2]["content"])
            self.assertIsNotNone(parsed, row["meta"])
            self.assertEqual(set(parsed), {"action", "target", "value", "why"})
            self.assertIn(parsed["action"],
                          {"navigate", "click", "type", "checkout", "halt", "finish"})

    def test_prompts_are_not_hand_rolled(self):
        for row in self.rows[:20]:
            user = row["messages"][1]["content"]
            self.assertIn("ELEMENTS:", user)
            self.assertNotIn("<|im_start|>", user)


if __name__ == "__main__":
    unittest.main()
