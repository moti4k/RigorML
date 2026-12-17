"""Keep a null result distinguishable from a policy that changed forecasts."""

import json
import os
from pathlib import Path
import unittest

import numpy as np

from benchmarks.system.auto.disagreements import report


class Disagreements(unittest.TestCase):
    def setUp(self):
        folder = Path(report.__file__).parent
        self.lock = json.loads((folder / "lock.json").read_bytes())
        self.runlog = json.loads((folder / "results.json").read_bytes())

    def test_population_and_activation(self):
        counts = report.summarize(self.lock, self.runlog)
        self.assertEqual(sum(r["full"]["n"] for r in counts.values()), 9696)
        self.assertEqual(sum(r["fresh"]["n"] for r in counts.values()), 9609)
        for group, n in (("history", 15), ("follow", 5)):
            self.assertEqual(counts[group]["switches"], 0)
            self.assertEqual(counts[group]["full"]["history"]["ties"], n)
        self.assertEqual(
            sum(r["full"]["majority"]["losses"] for r in counts.values()), 12
        )

    @unittest.skipUnless(os.name == "posix", "Study worker uses Unix resource limits")
    def test_can_switch_when_complementary(self):
        from benchmarks.system.auto.disagreements import study

        self.assertEqual(study.sources(), self.lock["source"])
        truth = np.zeros(6)
        bank = dict(
            plain=np.array([1, 1, 0, 0, 0, 0]),
            minimal=np.array([0, 0, 1, 1, 0, 0]),
            analogy=np.array([0, 0, 0, 0, 1, 1]),
        )
        decision = study.decide(truth, bank)
        self.assertEqual(decision["winner"], "plain")
        self.assertTrue(decision["combined"]["switch"])
        bank["minimal"][0] = 2
        self.assertEqual(study.majority(bank, "plain")[0], 1)
        self.assertFalse(study.decide(truth, bank)["combined"]["switch"])

    def test_reject_tampering(self):
        row = self.runlog["results"]["Adiac"]
        row["full"]["broken"] += 1
        with self.assertRaises(ValueError):
            report.summarize(self.lock, self.runlog)
        row["full"]["broken"] -= 1
        row["choice"]["winner"] = "minimal"
        with self.assertRaises(ValueError):
            report.summarize(self.lock, self.runlog)
