"""QSA retrieval: Born weights, relative phase, superposition, determinism."""
import math
import unittest

from megatronx.memory import EternalKV
from megatronx.qsa import (QSA, born_score, born_weights, overlap, rotate, to_amps,
                           to_pairs)


def _vec(re: float, im: float, channels: int = 4) -> list[float]:
    """Same (re, im) in every channel — payload and phase are separable."""
    out: list[float] = []
    for _ in range(channels):
        out.extend([re, im])
    return out


class BornRuleTest(unittest.TestCase):
    def test_identical_amplitudes_score_one(self):
        q = to_amps([1.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(born_score(q, q), 1.0, places=12)

    def test_orthogonal_amplitudes_score_zero(self):
        q = [1 + 0j, 0j]
        z = [0j, 1 + 0j]
        self.assertAlmostEqual(born_score(q, z), 0.0, places=12)

    def test_born_weight_includes_interference(self):
        """A real dot product would score these two equally; the Born rule
        does not, because the cross terms survive in amplitude space."""
        q = [1 + 0j, 1 + 0j]
        aligned = [1 + 0j, 1 + 0j]       # in phase  -> constructive
        opposed = [1 + 0j, -1 + 0j]      # pi out    -> destructive
        self.assertGreater(born_score(q, aligned), born_score(q, opposed))
        self.assertAlmostEqual(born_score(q, opposed), 0.0, places=12)

    def test_score_is_bounded(self):
        for re_ in (-3.0, -0.5, 0.0, 0.7, 5.0):
            for im_ in (-2.0, 0.0, 1.5):
                s = born_score([1 + 0j, 0.3 + 0.1j], [re_ + im_ * 1j, 0.2j])
                self.assertGreaterEqual(s, 0.0)
                self.assertLessEqual(s, 1.0)

    def test_phase_only_shift_does_not_change_score(self):
        """An overall phase is unobservable — as it must be in quantum
        mechanics, and this is the property that keeps QSA stable."""
        z = [1 + 0j, 0.5 - 0.2j]
        s1 = born_score(z, z)
        s2 = born_score([a * complex(math.cos(0.7), math.sin(0.7)) for a in z], z)
        self.assertAlmostEqual(s1, s2, places=12)

    def test_pair_conversion_roundtrip(self):
        pairs = [1.0, 2.0, -3.0, 0.5]
        self.assertEqual(to_pairs(to_amps(pairs)), pairs)


class RotationTest(unittest.TestCase):
    def test_rotate_then_conjugate_recovers_overlap(self):
        kv = EternalKV(channels=4)
        amps = [1 + 0j, 0.5 + 0.25j]
        r = rotate(amps, 3, kv.freqs)
        self.assertAlmostEqual(abs(overlap(r, r)), abs(overlap(amps, amps)),
                               places=10)


class QAOverDiaryTest(unittest.TestCase):
    def setUp(self):
        self.kv = EternalKV(channels=4)
        self.kv.append("observation", {"url": "a"}, vector=_vec(1.0, 0.0))
        self.kv.append("observation", {"url": "b"}, vector=_vec(0.0, 1.0))
        self.kv.append("decision", {"act": "click"}, vector=_vec(1.0, 0.0))

    def test_entries_without_vectors_are_skipped(self):
        self.kv.append("note", {"text": "no vector"})
        qsa = QSA(self.kv)
        self.assertEqual(len(qsa.candidates()), 3)

    def test_recall_returns_k_best_first(self):
        qsa = QSA(self.kv)
        hits = qsa.recall(_vec(1.0, 0.0), k=2, kind="observation")
        self.assertEqual(len(hits), 2)
        scored = qsa.scores(_vec(1.0, 0.0), kind="observation")
        self.assertEqual([e.tag for e in hits], [e.tag for e, _ in scored[:2]])
        self.assertGreaterEqual(scored[0][1], scored[1][1])

    def test_query_at_an_entry_tag_recalls_that_entry(self):
        """Querying in an entry's own frame must return it with weight ~1."""
        qsa = QSA(self.kv)
        hits = qsa.recall(_vec(1.0, 0.0), k=1, kind="observation", query_tag=0)
        self.assertEqual(hits[0].payload["url"], "a")
        self.assertGreater(qsa.scores(_vec(1.0, 0.0), query_tag=0,
                                      kind="observation")[0][1], 0.99)

    def test_weights_form_a_distribution(self):
        qsa = QSA(self.kv)
        w = qsa.weights(_vec(1.0, 0.0))
        self.assertAlmostEqual(sum(p for _, p in w), 1.0, places=10)
        self.assertTrue(all(p >= 0.0 for _, p in w))

    def test_kind_filter(self):
        qsa = QSA(self.kv)
        hits = qsa.recall(_vec(1.0, 0.0), k=5, kind="decision")
        self.assertEqual([h.kind for h in hits], ["decision"])

    def test_tag_filter_is_absolute(self):
        qsa = QSA(self.kv)
        hits = qsa.recall(_vec(1.0, 0.0), k=5, tags=[0, 2])
        self.assertEqual(sorted(h.tag for h in hits), [0, 2])

    def test_superposition_keeps_amplitude_and_phase(self):
        kv = EternalKV(channels=4)
        kv.append("observation", {"url": "x"}, vector=_vec(0.0, 1.0))
        amps = QSA(kv).superpose(_vec(0.0, 1.0), k=1, query_tag=0)
        self.assertEqual(len(amps), 4)
        self.assertAlmostEqual(abs(amps[0]), 1.0, places=10)   # one entry => w=1
        self.assertAlmostEqual(amps[0].imag, 1.0, places=10)   # phase kept
        self.assertAlmostEqual(amps[0].real, 0.0, places=10)

    def test_superposition_mixes_entries(self):
        amps = QSA(self.kv).superpose(_vec(1.0, 0.0), k=3)
        self.assertGreater(len(amps), 0)
        self.assertLessEqual(abs(amps[0]), 1.0)

    def test_relative_phase_prefers_nearby_tags(self):
        """Two entries with the same payload at different tags: querying at the
        later tag must prefer the later entry. This is the whole point of
        rotating by absolute tag."""
        kv = EternalKV(channels=4)
        kv.append("observation", {"url": "early"}, vector=_vec(1.0, 0.0))
        kv.append("observation", {"url": "late"}, vector=_vec(1.0, 0.0))
        qsa = QSA(kv)
        hits = qsa.weights(_vec(1.0, 0.0), query_tag=1, kind="observation")
        self.assertEqual(hits[0][0].payload["url"], "late")

    def test_semantic_mode_removes_tag_bias(self):
        """Same payload at two tags: positional mode prefers the near one,
        semantic mode scores both exactly 1.0 and falls back to tag order."""
        kv = EternalKV(channels=4)
        kv.append("observation", {"url": "early"}, vector=_vec(1.0, 0.0))
        kv.append("observation", {"url": "late"}, vector=_vec(1.0, 0.0))
        near = QSA(kv, positional=True).recall(
            _vec(1.0, 0.0), k=2, query_tag=1)
        self.assertEqual(near[0].payload["url"], "late")
        sem = QSA(kv, positional=False).recall(_vec(1.0, 0.0), k=2)
        self.assertEqual([e.tag for e in sem], [0, 1])

    def test_semantic_scores_are_exactly_one_for_identical_payloads(self):
        kv = EternalKV(channels=4)
        for _ in range(7):
            kv.append("observation", {"url": "same"}, vector=_vec(1.0, 0.0))
        scored = QSA(kv, positional=False).scores(_vec(1.0, 0.0))
        for _, s in scored:
            self.assertAlmostEqual(s, 1.0, places=12)

    def test_empty_diary_is_safe(self):
        kv = EternalKV()
        qsa = QSA(kv)
        self.assertEqual(qsa.recall(_vec(1.0, 0.0)), [])
        self.assertEqual(qsa.superpose(_vec(1.0, 0.0)), [])
        self.assertIn("nothing remembered", qsa.digest_latest())

    def test_deterministic(self):
        qsa = QSA(self.kv)
        a = [e.tag for e in qsa.recall(_vec(0.0, 1.0), k=3)]
        b = [e.tag for e in qsa.recall(_vec(0.0, 1.0), k=3)]
        self.assertEqual(a, b)

    def test_born_weights_are_a_distribution(self):
        p = born_weights([0.25, 0.5, 0.25])
        self.assertEqual(p, [0.25, 0.5, 0.25])
        self.assertAlmostEqual(sum(p), 1.0, places=12)

    def test_born_weights_are_uniform_when_all_orthogonal(self):
        """No information must not invent a winner."""
        p = born_weights([0.0, 0.0, 0.0])
        self.assertEqual(p, [1 / 3, 1 / 3, 1 / 3])


if __name__ == "__main__":
    unittest.main()
