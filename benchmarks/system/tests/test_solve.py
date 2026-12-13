from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from benchmarks.system import decision_report
from ml_system import sealed, solve
from ml_system.runner import write_json


class SolveTests(unittest.TestCase):
    def test_summary_replay(self):
        directory = decision_report.SPEC.parent
        self.assertEqual(decision_report.replay(directory),
                         sealed.read(directory / "decision-c95-summary.json"))

    def test_contract(self):
        for task, baseline in [
            (dict(target="y", metric="log_loss", text="document"), "text_word"),
            (dict(target=["price", "income"], metric="log_rmse"), "extra_trees_independent"),
            (dict(target="y", metric="rmse"), "linear_onehot"),
        ]:
            contract = dict(task=dict(task, name="demo", split="iid"), search=dict(folds=4))
            options = solve.normalize(contract)["search"]
            self.assertEqual(options["candidates"][0], baseline)
            self.assertEqual(options["max_fits"], 15)
            with self.assertRaises(ValueError):
                solve.normalize(dict(contract, search=dict(policy="guided")))
            with self.assertRaises(ValueError):
                solve.normalize(dict(contract, search=dict(max_fits=11)))

    def test_fit_freeze_replay_and_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            run, contract = folder / "run", folder / "contract.json"
            csv = folder / "source.csv"
            arr = np.random.default_rng(42).normal(size=(144, 3))
            df = pd.DataFrame(arr, columns=["a", "b", "c"])
            df["y"] = np.where(arr[:, 0] + arr[:, 1] > .5, "yes", "no")
            df.to_csv(csv, index=False)
            write_json(contract, dict(task=dict(name="smoke", metric="f1", target="y", split="iid")))
            solve.run(contract, csv, run, isolation="phases", defer=True)
            self.assertFalse((run / "result.json").exists())
            result = solve.grade(run)
            self.assertEqual(result["fits"], 12)
            self.assertEqual(result, solve.run(contract, csv, run, isolation="phases"))
            held = pd.read_parquet(run / "public/holdout.parquet")
            held[["c", "a", "b"]].to_csv(folder / "future.csv", index=False)
            solve.predict(run, folder / "future.csv", folder / "submission.csv")
            output = pd.read_csv(folder / "submission.csv")
            expected = pd.read_parquet(run / "solution/selected.parquet").reset_index(drop=True)
            pd.testing.assert_frame_equal(output, expected)
            with self.assertRaises(FileExistsError):
                solve.predict(run, folder / "future.csv", folder / "submission.csv")
            with self.assertRaisesRegex(ValueError, "Frozen record"):
                solve.run(contract, csv, run, isolation="phases", comparators=[0])
            (run / "solution/selected.parquet").write_bytes(b"tamper")
            with self.assertRaisesRegex(ValueError, "Held predictions changed"):
                solve.grade(run)
            (run / "decision.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Changed inputs"):
                solve.predict(run, csv, folder / "other.csv")
