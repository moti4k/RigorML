from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from benchmarks.system import decision_diagnostics, decision_report
from ml_system import diagnose, resampled, sealed, solve
from ml_system.runner import write_json
from ml_system.task import Task


class DiagnosisTests(unittest.TestCase):
    def test_confirmed_receipts(self):
        spec = decision_report.CONFIRMATION
        self.assertEqual(decision_report.replay(spec.parent, spec),
                         sealed.read(spec.parent / "decision-c96-summary.json"))
        summary = decision_diagnostics.verify(decision_diagnostics.ARTIFACT)
        self.assertEqual(summary["c95"]["same_probabilities_at_0.5"]["positive"], 4)
        self.assertEqual(summary["c96"]["same_probabilities_at_0.5"]["positive"], 1)

    def test_absent_top_bucket_and_no_independent_replication(self):
        task = Task("rank", "label", "average_precision", "group", group="author")
        y = np.array([1, 0, 1, 0])
        p = np.array([.95, .7, .3, .1])
        values = np.column_stack((1-p, p))
        labels = np.arange(2)
        weights = np.array([[0, .5, .5, 0.]])
        self.assertEqual(resampled.metric_draws(task, y, labels, values, weights)[0], .5)
        test = diagnose.paired(task, y, labels, np.zeros(4), {"selected": values, "a": values},
                               {"a": ["a"]}, 50, 97)
        self.assertEqual(test["valid"], 0)
        self.assertEqual(test["comparisons"]["a"]["interval"], [None, None])

    def test_group_level_comparison_uses_mean_scores(self):
        task = Task("test", "y", "rmse", "group", group="fold")
        y = np.zeros(8)
        forecasts = {"selected": y, "a": y+1, "b": y-1}
        out = diagnose.paired(task, y, None, np.repeat([0, 1], 4), forecasts, {"both": ["a", "b"]}, 100, 1)
        self.assertEqual(out["units"], 2)
        self.assertEqual(out["comparisons"]["both"]["interval"], [1., 1.])

    def test_resampled_model_and_diagnosis_without_pickle(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            run, contract = path / "run", path / "contract.json"
            df = pd.DataFrame(dict(text=["this is " + ("bright" if i % 2 else "dark") + str(i % 5)
                                         for i in range(150)], target=[i % 2 for i in range(150)]))
            df.to_csv(path / "train.csv", index=False)
            write_json(contract, dict(task=dict(name="text", metric="f1", target="target", split="iid", text="text")))
            report = solve.run(contract, path / "train.csv", run, isolation="phases", strategy="resampled")
            self.assertEqual(report["resampling"]["draws"], 128)
            self.assertEqual(report["fits"], 12)
            solve.predict(run, path / "train.csv", path / "scored.csv")
            self.assertEqual(len(pd.read_csv(path / "scored.csv")), len(df))
            (run / "solution/predictor.joblib").unlink()
            estimates = diagnose.inspect(run, draws=64)
            self.assertEqual(estimates["selected"], report["scores"]["selected"])
            self.assertIn("same_probabilities_at_0.5", estimates["comparisons"])
            with self.assertRaises(FileNotFoundError):
                solve.predict(run, path / "train.csv", path / "other.csv")
