from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from benchmarks.system import calibration_report
from ml_system import decision, diagnose, library, solve
from ml_system.runner import write_json
from ml_system.task import Task


class TemperatureTests(unittest.TestCase):
    def test_scale_after_mixing(self):
        task = Task("case", "label", "log_loss", "iid")
        y = np.array([0, 1, 2, 0, 2, 1])
        labels = np.unique(y)
        values = [np.eye(3)[y]*.4+.2, np.full((6, 3), 1/3)]
        stack = {"rule": {"parts": [7, 25]}}
        scaled = library.calibrate(task, y, labels, values, stack)
        self.assertEqual(stack, {"rule": {"parts": [7, 25]}})
        self.assertLess(scaled["development_after"], scaled["development_before"])
        self.assertLess(scaled["rule"]["temperature"], 1.)
        initial = decision.combine(task, values, stack["rule"])
        adjusted = decision.combine(task, values, scaled["rule"])
        power = initial ** (1/scaled["rule"]["temperature"])
        np.testing.assert_allclose(adjusted, power/power.sum(1, keepdims=True))
        np.testing.assert_array_equal(initial.argmax(1), adjusted.argmax(1))
        flat = library.calibrate(task, y, labels, [values[1]]*2, stack)
        self.assertEqual(flat["rule"], stack["rule"])
        with self.assertRaisesRegex(ValueError, "unscaled"):
            library.calibrate(task, y, labels, values, scaled)
        with self.assertRaisesRegex(ValueError, "log_loss"):
            solve.normalize(dict(task=dict(name="case", target="y", metric="f1", split="iid")), "calibrated")

    def test_calibrated_replay(self):
        for strategy in ("calibrated", "consensus"):
            with self.subTest(strategy=strategy):
                self.check_strategy(strategy)

    def check_strategy(self, strategy):
        reference = "unscaled" if strategy == "calibrated" else "calibrated"
        rule = "calibration" if strategy == "calibrated" else "consensus"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            run, spec, csv = path / "run", path / "spec.json", path / "data.csv"
            arr = np.random.default_rng(42).normal(size=(180, 3))
            df = pd.DataFrame(arr, columns=["a", "b", "c"])
            df["y"] = np.asarray(list("abc"))[np.argmax(arr, axis=1)]
            df.to_csv(csv, index=False)
            write_json(spec, dict(task=dict(name="demo", target="y", metric="log_loss", split="iid")))
            opts = dict(strategy=strategy, isolation="phases")
            report = solve.run(spec, csv, run, **opts)
            self.assertEqual(report["fits"], 12)
            self.assertEqual(report["selected"], report[rule]["rule"])
            self.assertEqual(report["stack"]["rule"]["parts"], report["selected"]["parts"])
            self.assertEqual(report, solve.run(spec, csv, run, **opts))
            analysis = diagnose.inspect(run, draws=15, include_confidence=True)
            gain = analysis["comparisons"][reference]["gain"]
            self.assertAlmostEqual(analysis["confidence"]["log_loss_gain"], gain)
            self.assertEqual(analysis["confidence"]["changed_top_class"], 0)
            self.assertAlmostEqual(gain, report["scores"][reference] - report["scores"]["selected"])
            raw, calibrated = (pd.read_parquet(run / f"solution/{n}.parquet") for n in ("unscaled", "selected"))
            pd.testing.assert_series_equal(raw.decision, calibrated.decision)
            pd.read_parquet(run / "public/holdout.parquet").to_csv(path / "new.csv", index=False)
            solve.predict(run, path / "new.csv", path / "out.csv")
            pd.testing.assert_frame_equal(pd.read_csv(path / "out.csv"), calibrated.reset_index(drop=True))

    def test_records(self):
        report = calibration_report.replay()
        self.assertEqual(report["c102"]["fits"], 120)
        self.assertEqual(report["c103"]["fits"], 84)
        self.assertEqual(report["c103"]["cases"], 26399)
