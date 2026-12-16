"""Verify the frozen transfer and calibration math without fitting large models."""

import json
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit
from ml_system.auto.prevalence import intercept
from benchmarks.system.auto.focus import study, diagnose


class FocusedStack(unittest.TestCase):
    def test_locked_scores(self):
        r = json.loads((study.HERE / "results.json").read_bytes())
        d = json.loads((study.HERE / "diagnosis.json").read_bytes())
        for record, file, name in [
            (r, study.__file__, "code"),
            (r, study.HERE / "sources.json", "inputs"),
            (r, study.HERE / "PROTOCOL.md", "design"),
            (d, study.HERE / "DIAGNOSIS.md", "design"),
            (d, diagnose.__file__, "code"),
            (d, diagnose.prevalence.__file__, "helper"),
            (d, study.HERE / "results.json", "primary"),
        ]:
            self.assertEqual(study.sha(file), record[name])
        self.assertEqual(r["base_fits"], 1280)
        self.assertEqual(r["stack_fits"], 240)
        self.assertEqual(len(r["tasks"]), 4)
        self.assertFalse(r["replicate"])
        for t, check in zip(r["tasks"], d["tasks"], strict=True):
            self.assertEqual(t["task"], check["task"])
            self.assertEqual(t["summary"], study.summary(t["runs"]))
            self.assertFalse(t["summary"]["passed"])
            self.assertEqual(t["summary"]["failed_fits"], 0)
            for name in ("all", "focus"):
                self.assertAlmostEqual(
                    check["mean"][name]["before"],
                    t["summary"]["mean"][name]["log_loss"],
                )
            self.assertEqual(check["max_auc_change"], 0.0)
            self.assertEqual(check["hashes"], 80)
            self.assertLess(
                check["mean"]["focus"]["after"], check["mean"]["focus"]["before"]
            )
            self.assertGreater(
                check["mean"]["focus"]["after"], check["mean"]["all"]["before"]
            )

    def test_order_and_rate(self):
        y = np.array([0, 1, 1, 0, 1])
        logits = np.array([-5.0, 0.1, 1.0, 2.0, 3.0])
        shift = intercept(logits, y)
        self.assertAlmostEqual(expit(logits + shift).mean(), y.mean(), places=12)
        self.assertAlmostEqual(intercept(logits + 17, y), shift - 17)
        for z, target in [
            ([1], [0, 1]),
            ([0, 1], [1, 1]),
            ([1, np.inf], [0, 1]),
            ([1, 1], [1, 2]),
        ]:
            with self.assertRaises(ValueError):
                intercept(z, target)

    def test_no_query_rank_leakage(self):
        ref = np.arange(100).reshape(50, 2)
        q = np.array([[4.0, 7.0], [5.0, 7.0]])
        a = study.ranks(ref, q)
        b = study.ranks(ref, np.vstack([q, [[1000.0, -1000.0]]]))
        np.testing.assert_array_equal(a, b[:2])
        self.assertTrue(np.isfinite(b).all())

    def test_constant_bank_falls_back(self):
        p, c = study.stack(np.zeros((10, 2)), np.arange(10) % 2, np.zeros((2, 2)), 421)
        self.assertTrue(c["focus"]["fallback"])
        self.assertTrue(c["random"]["fallback"])
        np.testing.assert_array_equal(p["all"], p["focus"])

    def test_check_sets_are_disjoint(self):
        rows = [
            (f, 0, "TEST" if f == i else "TRAIN", i)
            for f in range(10)
            for i in range(10)
        ]
        d = pd.DataFrame(rows, columns=["fold", "repeat", "kind", "row"])
        self.assertEqual(len(study.partition(d, 10)), 10)
        d.loc[d.fold == 0, "kind"] = d.loc[d.fold == 1, "kind"].to_numpy()
        with self.assertRaises(ValueError):
            study.partition(d, 10)
