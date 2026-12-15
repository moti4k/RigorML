"""Archive verification and a rare-class regression test without FLAML."""

import math
import unittest
from copy import deepcopy

import numpy as np

from benchmarks.system.auto.compute import replay, run, worker
from ml_system.auto.seal import load


class ComputeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load(run.HERE / "scores.json", replay.ARCHIVE)

    def test_decisions_are_recoverable(self):
        result = replay.verify(self.report)
        self.assertEqual(len(result), 2)
        follow = replay.sensitivity(self.report)
        self.assertTrue(
            all(x["without_xd6"]["families"] == 19 for x in follow.values())
        )
        for rec in result.values():
            for pair in rec["comparisons"].values():
                self.assertEqual(pair["wins"] + pair["ties"] + pair["losses"], 20)

    def test_reject_incomplete_or_altered_runs(self):
        for fault in ("time", "loss", "split", "arm", "label", "forecast", "mass"):
            report = deepcopy(self.report)
            row = next(
                r for r in report["runs"].values() if not r["arms"]["hybrid"]["timeout"]
            )
            arm = row["arms"]["hybrid"]
            if fault == "time":
                arm["cpu"] = run.CAP + 1
            if fault == "arm":
                del row["arms"]["flaml"]
            if fault == "loss":
                row["loss"]["hybrid"] = math.inf
            if fault == "forecast":
                arm["sha256"] = "0" * 64
            if fault == "label":
                arm["info"]["classes"].pop()
            if fault == "split":
                arm["info"]["layout"] = "x"
            if fault == "mass":
                arm["info"]["stack"]["weights"] = {"native": 0.9}
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                replay.verify(report)

    def test_tuning_class_missing_and_ties(self):
        class Model:
            classes_ = np.arange(3)

            def predict_proba(self, x):
                return np.array([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1]])

        score, stats = worker.score_validation(None, [0, 1], Model())
        self.assertAlmostEqual(score, -math.log(0.7))
        self.assertEqual(score, stats["log_loss"])
        pairs = run.paired([{"loss": {"a": 0.0, "b": 0.0}}] * 6, "a", "b")
        self.assertEqual(pairs["ties"], 6)
        self.assertEqual(pairs["interval"], [0, 0])
