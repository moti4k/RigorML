from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from benchmarks.system import stack_report
from ml_system import decision, diagnose, library, solve
from ml_system.runner import write_json
from ml_system.task import Task


class LibraryTests(unittest.TestCase):
    def test_complements_and_ties(self):
        y = np.array([3., 6., 9.])
        forecasts = [y+1, y+1, y-1]
        task = Task("case", "y", "rmse", "iid")
        result = library.fit(task, y, None, forecasts, ["early", "copy", "late"])
        self.assertEqual(result["rule"]["parts"], [16, 0, 16])
        self.assertEqual(result["development_score"], 0)
        self.assertEqual(result["sequence"][:2], [0, 2])
        with self.assertRaisesRegex(ValueError, "aligned"):
            library.fit(task, y, None, forecasts, ["copy", "copy", "late"])
        with self.assertRaisesRegex(ValueError, "Invalid"):
            library.fit(task, y, None, [y, y*np.nan], ["a", "b"])

    def test_multi_target_log_domain(self):
        y = np.array([[1., 3.], [2., 4.], [10., 11.]])
        for metric, shift in [("log_rmse", 0), ("rmsle", 1)]:
            task = Task("multi", ["first", "second"], metric, "iid")
            values = [(y+shift)*f-shift for f in (.5, 2.)]
            record = library.fit(task, y, None, values, ["a", "b"])
            self.assertTrue(record["rule"]["log_space"])
            np.testing.assert_allclose(decision.combine(task, values, record["rule"]), y)

    def test_f1_and_probabilities(self):
        task = Task("binary", "y", "f1", "group", group="author")
        y = np.array(["neg", "pos", "pos"])
        probs = np.array([[.65, .35], [.64, .36], [.3, .7]])
        values = [probs, np.full_like(probs, .5)]
        record = library.fit(task, y, np.unique(y), values, ["a", "b"])
        self.assertEqual(record["rule"]["threshold"], .35)
        self.assertEqual(record["development_score"], 1.)
        np.testing.assert_allclose(decision.combine(task, values, record["rule"]), probs)
        with self.assertRaisesRegex(ValueError, "order"):
            library.fit(task, y, np.unique(y)[::-1], values, ["a", "b"])
        with self.assertRaisesRegex(ValueError, "probability"):
            library.fit(task, y, np.unique(y), [probs, probs+1], ["a", "b"])

    def test_expanded_export(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            run, spec, csv = path / "run", path / "spec.json", path / "data.csv"
            df = pd.DataFrame(np.random.default_rng(42).normal(size=(180, 3)), columns=list("abc"))
            df["y"] = np.where(df.a*df.b > .1, "yes", "no")
            df.to_csv(csv, index=False)
            write_json(spec, dict(task=dict(name="demo", metric="log_loss", split="iid", target="y")))
            opts = dict(isolation="phases", strategy="feature-stack")
            report = solve.run(spec, csv, run, **opts)
            self.assertEqual(report["fits"], 24)
            self.assertEqual(len(report["recipes"]), 6)
            stack_report.validate_stack(report)
            self.assertEqual(report, solve.run(spec, csv, run, **opts))
            contrasts = diagnose.inspect(run, draws=15)["comparisons"]
            self.assertTrue({"raw_stack", "raw_stack_vs_original", "replacement", "original"} <= contrasts.keys())
            held = pd.read_parquet(run / "public/holdout.parquet")
            held.to_csv(path / "new.csv", index=False, float_format="%.17g")
            solve.predict(run, path / "new.csv", path / "out.csv")
            expected = pd.read_parquet(run / "solution/selected.parquet").reset_index(drop=True)
            pd.testing.assert_frame_equal(pd.read_csv(path / "out.csv"), expected)
            with self.assertRaisesRegex(ValueError, "Frozen record"):
                solve.run(spec, csv, run, isolation="phases", strategy="features")

    def test_registered_counts(self):
        report = stack_report.replay()
        self.assertEqual(report["panels"], 61)
        self.assertEqual(report["fits"], dict(c95=348, c96=192, c101=384))
        self.assertEqual(report["comparisons"]["c100"]["codex"]["sources"], 30)
        self.assertEqual(report["comparisons"]["c101"]["replacement"]["sources"], 16)
