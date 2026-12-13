import unittest

import numpy as np
import pandas as pd

from ml_system import investigate, probe


class ProbeTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.data = pd.DataFrame(dict(a=rng.normal(size=120), b=rng.normal(size=120)))
        self.data["outcome"] = np.where(self.data.a * self.data.b > 0, "positive", "negative")

    @staticmethod
    def plan(frame, *, task="classification", metric="accuracy", **kwargs):
        return investigate.plan("Test pair products", frame, "outcome", task=task, metric=metric,
                                use_notebooks=False, **kwargs)

    def test_paired_score_and_replay(self):
        trial = self.plan(self.data, k=2)
        out = probe.run(trial, self.data)
        self.assertEqual(out, probe.run(trial, self.data.sample(frac=1, random_state=1)))
        self.assertEqual(out["fits"], 18)
        self.assertEqual(out["shared_control_fits_saved"], 6)
        self.assertEqual(out["tests"][0]["id"], "interactions")
        self.assertEqual(out["tests"][0]["development"], "positive_twice")
        self.assertIn("positive twice", investigate.html(trial, out))
        for repeat in out["panels"]:
            self.assertEqual(sum(repeat["held_rows"]), len(self.data))
        with self.assertRaises(ValueError):
            investigate.html(trial, dict(out, plan_sha256="changed"))

    def test_binding_and_time(self):
        trial = self.plan(self.data)
        with self.assertRaises(ValueError):
            probe.run(trial, self.data.assign(outcome=self.data.outcome.shift(fill_value="positive")))
        with self.assertRaises(ValueError):
            probe.run(dict(trial, metric="log_loss"), self.data)
        timed = self.data.assign(clock=range(len(self.data)))
        with self.assertRaises(ValueError):
            probe.run(self.plan(timed, time="clock"), timed)
        leak = self.data.assign(leak=self.data.outcome)
        with self.assertRaises(ValueError):
            probe.run(self.plan(leak), leak)

    def test_grouped_regression(self):
        f = self.data.assign(group=np.repeat(range(12), 10), outcome=self.data.a * self.data.b)
        trial = self.plan(f, task="regression", metric="RMSE", k=1, group="group")
        with self.assertRaises(ValueError):
            probe.run(trial, f)
        report = probe.run(trial, f, group="group")
        self.assertTrue(report["distinct_partitions"])
        self.assertEqual(report["tests"][0]["development"], "positive_twice")
        for i, panel in enumerate(report["panels"]):
            gain = report["tests"][0]["gains"]["rmse"][i]
            self.assertEqual(gain, panel["results"]["baseline"]["metrics"]["rmse"] -
                             panel["results"]["interactions"]["metrics"]["rmse"])
        mixed = pd.concat([f, f.head(1).assign(group=99)], ignore_index=True)
        with self.assertRaises(ValueError):
            probe.run(self.plan(mixed, task="regression", metric="mae", group="group"), mixed, group="group")

    def test_mixed_types_skips_and_missingness(self):
        f = self.data.assign(kind=["level"+str(i % 20) for i in range(len(self.data))])
        f.loc[::13, "kind"] = None
        f.loc[::7, "a"] = np.nan
        result = probe.run(self.plan(f, k=20, metric="log_loss"), f)
        self.assertIn("calibration", result["skipped"])
        self.assertIn("oof-average", result["skipped"])
        self.assertTrue({"missingness", "category-pooling"}.issubset({r["id"] for r in result["tests"]}))
        self.assertEqual(result["metric"], "log_loss")
