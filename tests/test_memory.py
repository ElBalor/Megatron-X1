import tempfile
import unittest
from pathlib import Path

from megatronx.memory import EternalKV


class TestEternalKV(unittest.TestCase):
    def test_tags_are_absolute_and_monotonic(self):
        kv = EternalKV()
        a = kv.append("observation", {"url": "a"})
        b = kv.append("observation", {"url": "b"})
        self.assertEqual((a, b), (0, 1))
        self.assertEqual([e.tag for e in kv.recover([1])], [1])

    def test_recovery_is_by_tag_not_slot(self):
        kv = EternalKV()
        for i in range(5):
            kv.append("observation", {"i": i})
        kv.entries.reverse()                     # simulate a shuffled store
        self.assertEqual(kv.recover([2])[0].payload["i"], 2)

    def test_vector_rotation_is_isometric_and_exact(self):
        kv = EternalKV()
        vector = [3.0, 4.0, -1.5, 2.5]
        tag = kv.append("state", {}, vector=vector)
        entry = kv.recover([tag])[0]
        stored_norm = sum(x * x for x in entry.vector) ** 0.5
        self.assertAlmostEqual(stored_norm, sum(x * x for x in vector) ** 0.5, 9)
        recovered = kv.payload_vector(entry)
        for got, want in zip(recovered, vector):
            self.assertAlmostEqual(got, want, 9)

    def test_persistence_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "diary.json"
            kv = EternalKV(path)
            kv.append("observation", {"price_usd": 9.8})
            kv.save()
            again = EternalKV(path)
            self.assertEqual(len(again), 1)
            self.assertEqual(again.recover([0])[0].payload["price_usd"], 9.8)


if __name__ == "__main__":
    unittest.main()
