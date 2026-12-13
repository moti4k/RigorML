from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from benchmarks.system import feature_report
from ml_system import diagnose, feature_search, resampled, solve, synthesis
from ml_system.runner import write_json
from ml_system.task import Task


class FeatureTests(unittest.TestCase):
    def test_map_stays_inside_fit(self):
        x = pd.DataFrame(dict(a=np.arange(6), b=[1, 2, np.nan, 3, 5, 6], c=["a"]*6, d=np.nan, e=0))
        for kind, width in [("ramps", 10), ("products", 1), ("oblique", 2)]:
            obj = synthesis.NumericMap(kind).fit(x)
            first = x.iloc[[1]]
            extra = x.copy()
            extra.loc[0, "a"] = 1e9
            result = obj.transform(extra[list(reversed(x.columns))])
            self.assertEqual(len(obj.describe()), width)
            pd.testing.assert_frame_equal(result.iloc[:, :5], extra)
            pd.testing.assert_frame_equal(result.iloc[[1]], obj.transform(first))
            self.assertTrue(np.isfinite(result.iloc[:, 5:].to_numpy()).all())
            self.assertLessEqual(result.iloc[:, 5:].abs().max().max(), 25)
            if kind == "ramps":
                np.testing.assert_array_equal(result.iloc[1, 5:10].to_numpy(dtype=float), [1, 0, 0, 0, 0])
            with self.assertRaisesRegex(ValueError, "schema"):
                obj.transform(x.drop(columns="d"))
            obj.fit(x[["d", "e"]])
            self.assertEqual(obj.describe(), [])
            pd.testing.assert_frame_equal(obj.transform(x[["d", "e"]]), x[["d", "e"]])
        with self.assertRaisesRegex(ValueError, "reserved"):
            synthesis.NumericMap("products").fit(x.assign(__superml_products_0=1))

    def test_pair_cap(self):
        x = np.random.default_rng(42).normal(size=(20, 67))
        i = synthesis.pairs(x)
        self.assertEqual(len(set(i)), 32)
        self.assertEqual(i, synthesis.pairs(x))
        self.assertTrue(all(left < right for left, right in i))
        self.assertEqual(synthesis.pairs(x[:, :3]), [(0, 1), (0, 2), (1, 2)])

    def test_decisions_and_short_windows(self):
        frame = pd.DataFrame(dict(t=[0, 0, 1, 1, 2, 2], g=[0, 1, 2, 3, 0, 0]))
        rows = np.arange(6)
        folds = [(None, part) for part in np.split(rows, 3)]
        task = Task("demo", "y", "rmse", "time", time="t")
        np.testing.assert_array_equal(resampled.sampling_units(task, frame, rows, folds), frame.t)
        wide = pd.DataFrame(dict(t=2*np.arange(9)))
        np.testing.assert_array_equal(resampled.sampling_units(task, wide, np.arange(9), folds), [0]*7+[1]*2)
        task2 = Task("demo", "y", "rmse", "group", group="g")
        np.testing.assert_array_equal(resampled.sampling_units(task2, frame, rows, folds), frame.g)
        values = {k: np.ones(6) for k in feature_search.SINGLES.values()}
        values["oblique"] = np.repeat([0., 0., 1.1], 2)
        values["ramps"] = values["products"] = np.full(6, .9)
        result = feature_search.select(task, np.zeros(6), None, [2]*3, values, .001)
        self.assertEqual(result["models"], ["ramps", "extra_trees_ordinal", "hist_ordinal"])
        self.assertEqual(result["comparisons"]["oblique"]["vetoes"], ["latest"])
        values["products"] = np.repeat([1.01, 1.01, 0.], 2)
        result = feature_search.select(task2, np.zeros(6), None, [2]*3, values, .11)
        self.assertEqual(result["comparisons"]["ramps"]["vetoes"], ["margin"])
        self.assertEqual(result["comparisons"]["products"]["vetoes"], ["majority"])
        self.assertEqual(result["models"][-1], "oblique")

    def test_budget_and_replay(self):
        contract = dict(task=dict(name="case", target="target", metric="rmse", split="iid"))
        with self.assertRaisesRegex(ValueError, "at least 24"):
            solve.normalize(dict(contract, search=dict(max_fits=23)), "features")
        with self.assertRaisesRegex(ValueError, "single-target"):
            solve.normalize(dict(task=dict(contract["task"], target=["a", "b"])), "features")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            run, spec, csv = path / "run", path / "case.json", path / "train.csv"
            write_json(spec, contract)
            x = np.random.default_rng(51).normal(size=(200, 3))
            df = pd.DataFrame(x, columns=["a", "b", "c"])
            df["target"] = x[:, 0]*x[:, 1]
            df.to_csv(csv, index=False)
            options = dict(strategy="features", isolation="phases")
            solve.run(spec, csv, run, defer=True, **options)
            self.assertFalse((run / "result.json").exists())
            report = solve.grade(run)
            self.assertEqual(report["fits"], 24)
            self.assertEqual(report["recipes"][0], "products")
            self.assertEqual(report, solve.run(spec, csv, run, **options))
            check = diagnose.inspect(run, draws=15)
            self.assertGreater(check["comparisons"]["products_vs_raw_linear"]["gain"], 0)
            df.iloc[:4][["b", "a", "c"]].to_csv(path / "x.csv", index=False)
            solve.predict(run, path / "x.csv", path / "out.csv")
            self.assertEqual(pd.read_csv(path / "out.csv").shape, (4, 1))
            next((run / "feature-attempts").glob("*.npy")).write_bytes(b"tamper")
            with self.assertRaisesRegex(ValueError, "Changed feature artifact"):
                solve.worker(run, False)

    def test_replay_studies(self):
        for seed, tasks in [(98, 24), (99, 16)]:
            record = feature_report.replay(seed)
            self.assertEqual(record["tasks"], tasks)
            self.assertEqual(record["fits"], 576)
            self.assertEqual(record["comparisons"]["ramps_vs_raw_linear"]["wins"], tasks*3//4)
