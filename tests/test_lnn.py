"""The actuator head: it must converge, respond to distance and urgency, and
serialise its state. It carries no weights, so there is nothing to train — the
property that matters is that the path it produces is inspectable.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from megatronx.lnn import LiquidActionHead


class TestLiquidActionHead(unittest.TestCase):
    def test_settle_reaches_target(self):
        head = LiquidActionHead()
        path = head.settle((640.0, 480.0))
        self.assertTrue(path)
        miss = ((head.state[0] - 640.0) ** 2 + (head.state[1] - 480.0) ** 2) ** 0.5
        self.assertLess(miss, 2.0)

    def test_tau_shrinks_with_distance(self):
        head = LiquidActionHead()
        self.assertGreater(head.tau(0.0), head.tau(500.0))

    def test_urgency_moves_further_in_the_same_dt(self):
        calm, urgent = LiquidActionHead(), LiquidActionHead()
        calm.step((400.0, 0.0), 0.05)
        urgent.step((400.0, 0.0), 0.05, urgency=2.0)
        self.assertGreater(urgent.state[0], calm.state[0])

    def test_state_is_serialisable(self):
        head = LiquidActionHead()
        head.settle((100.0, 50.0))
        state = head.state_dict()
        self.assertEqual(len(state["state"]), 2)
        self.assertGreater(state["points"], 0)


if __name__ == "__main__":
    unittest.main()
