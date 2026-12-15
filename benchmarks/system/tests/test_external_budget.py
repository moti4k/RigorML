"""Audit the archived AutoML contrast with no optional training dependencies."""

import unittest
from benchmarks.system.auto.history.comparator import run, extended
from ml_system.auto.seal import load


class Budget(unittest.TestCase):
    def test_both_search_caps(self):
        a = load(run.ROOT / "scores.json", extended.ORIGINAL)
        b = load(
            run.ROOT / "extended.json",
            "b2db812d99d78f36b08f739b66f4f69a0064bd8f15e3c8532734f1f16e5e66db",
        )
        self.assertEqual(a["locked"], b["initial"])
        x, y = run.summarize(a), extended.summary(b)
        for s in run.recipes.SEEDS:
            self.assertEqual(x[s]["attempts"], 32)
            self.assertEqual(sum(y[s]["trials"].values()), 320)
            self.assertEqual(y[s]["paired"]["losses"], 6)
        self.assertEqual(x[181]["four"]["wins"], 7)
        self.assertEqual(x[739]["four"]["wins"], 4)
        b["runs"].pop("109-181")
        with self.assertRaises(ValueError):
            extended.summary(b)
