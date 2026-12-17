"""Tests for request uncertainty and development-only discovery."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmarks.system.auto.intake import evaluate
from benchmarks.system.tests import test_split_audit as helpers
from ml_system.auto import brief, intake, pair_scan, support, split_audit, squared_gain
from ml_system.studio import review


class Requests(unittest.TestCase):
    def test_control(self):
        self.assertEqual(
            evaluate.run(), json.loads((evaluate.HERE / "results.json").read_text())
        )

    def test_language(self):
        for text in [
            "Есть идея",
            "Есть 100 мс",
            "No budget",
            "not downloaded",
            "файл CSV не готов",
        ]:
            self.assertEqual(intake.hints(text)["data"]["value"], "unknown")
        self.assertEqual(
            intake.hints("Нет данных, есть файл schema.csv")["data"]["value"], "missing"
        )
        self.assertEqual(
            intake.hints("Only five labeled images")["data"]["value"], "thin"
        )
        self.assertEqual(
            intake.hints("Kaggle photos", purpose="production")["purpose"]["value"],
            "production",
        )
        self.assertEqual(
            intake.hints("no data", data="thin")["data"]["origin"], "explicit"
        )

    def test_no_assumption(self):
        job = brief.start("Forecast demand", "unknown", "series", "blind")
        self.assertIn("Inspect", brief.focus(job)["next"])
        self.assertIn("release", job["research"]["discovery"])
        self.assertNotIn("sanitized", job["research"]["evidence"])


class Panel(unittest.TestCase):
    def test_trace(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trace.csv"
            head = ",".join(split_audit.FIELDS + split_audit.TRACE) + "\n"

            def check(first, last):
                path.write_text(
                    head
                    + "d,s,1,1,fit,x,a,1,2,1,1\n"
                    + f"d,s,1,1,dev,y,b,4,5,{first},{last}\n"
                )
                return split_audit.audit(path, 2, "grouped-forward", "s", [])[0]

            self.assertEqual(check(4, 0)["violations"], 0)
            self.assertEqual(check(5, 0)["counts"]["late_feature_units"], 1)
            self.assertEqual(check(4, 1)["counts"]["preprocess_dev_rows"], 1)
            with self.assertRaises(ValueError):
                check("", 0)
            with self.assertRaises(ValueError):
                check(4, 2)

    def test_group_cv(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(48, 3))
        x[0] = x[7] = x[8]
        y = x[:, 0] + x[:, 1]
        g = np.repeat(np.arange(8), 6)
        results = support.compare(x, y, g)
        self.assertEqual(
            results["diagnostics"]["groups"]["overlapping_groups"], [0] * 4
        )
        self.assertEqual(results["profile"]["repeated_patterns_across_groups"], 1)
        self.assertEqual(results["profile"]["redundant_rows"], 2)
        panel = results["rmse"]["groups"]
        self.assertEqual(panel[results["choices"]["groups"]], min(panel.values()))
        self.assertLess(panel["ridge"], panel["trees"])
        with self.assertRaises(ValueError):
            support.compare(x, y, g % 3)
        with self.assertRaises(ValueError):
            support.compare(x, y, g, lambda *args: np.zeros(1))

    def test_ties(self):
        result = support.bootstrap(
            dict(trees=np.zeros(4), other=np.zeros(4)), [0, 0, 1, 2]
        )
        self.assertEqual(result["strict_switch"], 0)
        self.assertEqual(result["win_share"]["trees"], 0.5)

    def test_correction(self):
        y = [1.0, 2.0, 3.0]
        for k, kind, expected in [
            (0, "identical", 0),
            (-1, "wrong direction", 0),
            (4, "overshoot", 0.25),
            (0.5, "improves", 1),
        ]:
            out = squared_gain.diagnose(y, np.zeros(3), np.multiply(k, y))
            self.assertEqual(out["diagnosis"], kind)
            self.assertAlmostEqual(out["development_factor"], expected)
        with self.assertRaises(ValueError):
            squared_gain.diagnose(y, [0], [1])
        with self.assertRaises(ValueError):
            squared_gain.diagnose(y, y, [0, 1, np.nan])

    def test_interaction(self):
        x = np.random.default_rng(12).normal(size=(100, 6))
        y = x[:, 0] * x[:, 2]
        with self.assertRaises(ValueError):
            pair_scan.screen(x, y)
        with self.assertRaises(ValueError):
            pair_scan.screen(x, np.zeros(len(x)), iid=True)
        s = pair_scan.screen(x, y, iid=True)
        self.assertEqual(s["pair"], [0, 2])
        self.assertLessEqual(s["max_p"], 0.05)
        self.assertGreaterEqual(s["max_p"], s["unadjusted_selected_p"])

    def test_cli_columns(self):
        with tempfile.TemporaryDirectory() as root:
            csv = Path(root) / "x.csv"
            csv.write_text("a,b,y,g\n" + "0,1,1,x\n" * 8)
            parser = argparse.ArgumentParser()
            commands = parser.add_subparsers()
            for module, cmd, flags in [
                (support, "support", ["--group", "g"]),
                (pair_scan, "pair-scan", ["--iid"]),
            ]:
                module.bind(commands)
                with self.assertRaises(ValueError):
                    module.main(
                        parser.parse_args(
                            [
                                cmd,
                                str(csv),
                                *flags,
                                "--target",
                                "y",
                                "--features",
                                "a",
                                "y",
                            ]
                        )
                    )


class TraceReview(unittest.TestCase):
    call = helpers.SplitAudit.call
    setUp = helpers.SplitAudit.setUp

    def test_quarantine(self):
        path = self.base / "indices.csv"
        path.write_text(
            ",".join(split_audit.FIELDS + split_audit.TRACE)
            + "\n"
            + "d,s,1,0,fit,r1,A,1,2,1,1\nd,s,1,0,dev,r2,B,4,5,5,1\n"
        )
        dst = self.base / "review"
        result = self.call(
            "--assignments",
            path,
            "--boundary",
            "grouped-forward",
            "--split-id",
            "s",
            "--assignment-count",
            2,
            "--control",
            "old",
            "--save",
            dst,
        )
        view = review.snapshot((dst, result["receipt"], False))
        self.assertEqual(view["boundary"]["features"], 1)
        self.assertEqual(view["boundary"]["preprocessing"], 1)
        self.assertEqual(view["pairs"], [])
