"""A lag screen, a predictive contrast and a held decision are different claims."""

from argparse import ArgumentParser
import copy
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml_system.auto import (
    timecheck as tc,
    time_eval,
    time_signals,
    time_features as ft,
    time_controls,
    seal,
)


class Timecheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = np.arange(4096)
        rng = np.random.default_rng(166)
        cls.x, cls.noise = rng.normal(size=(2, len(cls.t)))
        cls.y = np.r_[np.zeros(6), cls.x[:-6]] + 0.1 * cls.noise
        cls.spec = dict(horizon=6, period=24)
        cls.pilot = tc.analyze(
            cls.t[:2048], cls.x[:2048], cls.y[:2048], pilot_only=True, **cls.spec
        )
        cls.report = tc.analyze(cls.t, cls.x, cls.y, frozen=cls.pilot, **cls.spec)

    def test_forecast_routing_does_not_replace_native_metrics(self):
        from examples.research.weekly import CARD
        from ml_system.auto.project import plan

        task = plan(CARD)
        self.assertIn("timecheck", task["temporal_review"]["optional"])
        self.assertIn("panels", task["temporal_review"]["fallback"])
        self.assertEqual(task["contract"], CARD["contract"])

    def test_stress_is_separate_and_requires_completed_pilot(self):
        pilot = tc.analyze(
            self.t[:2048],
            self.x[:2048],
            self.y[:2048],
            pilot_only=True,
            stress=True,
            **self.spec,
        )
        self.assertIsNone(pilot["stress"])
        with self.assertRaisesRegex(ValueError, "settings"):
            tc.analyze(self.t, self.x, self.y, frozen=pilot, **self.spec)
        r = tc.analyze(self.t, self.x, self.y, frozen=pilot, stress=True, **self.spec)
        self.assertEqual(r["transfer"], self.report["transfer"])
        self.assertEqual(len(r["stress"]["tests"]), 6)
        for v in r["stress"]["models"].values():
            for fold in v:
                self.assertEqual(
                    set(fold["rmse"]), {"history", "source", "state", "delayed"}
                )
                self.assertEqual(fold["rows"], 1018)
                self.assertEqual(set(fold["rmse"]), set(fold["prediction_sha256"]))

    def test_offline_view_checks_and_escapes(self):
        from ml_system.auto import time_report

        report = copy.deepcopy(self.report)
        report["transfer"]["later_long"] = "<script>invalid()</script>"
        report["columns"] = ["private-id", "secret", "hidden"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "input.json"
            dest = root / "answer.html"
            source.write_bytes(seal.encode(report))
            parser = ArgumentParser()
            time_report.bind(parser.add_subparsers())

            def run():
                time_report.main(
                    parser.parse_args(
                        [
                            "time-report",
                            str(source),
                            str(dest),
                            "--expect",
                            receipt,
                            "--lang",
                            "ru",
                        ]
                    )
                )

            receipt = "0" * 64
            with self.assertRaisesRegex(ValueError, "receipt"):
                run()
            self.assertFalse(dest.exists())
            receipt = seal.sha(source)
            run()
            page = dest.read_text()
            self.assertNotIn("<script>", page)
            self.assertIn("&lt;script&gt;", page)
            self.assertNotIn("private-id", page)
            self.assertIn("Цена раннего отсева", page)
            self.assertEqual(page.count("<details>"), 13)
            with self.assertRaises(FileExistsError):
                run()

    def test_calendar_and_target_purge(self):
        for size in (4096, 4097, 4098, 4099):
            c = time_eval.windows(size, 24, 6)
            for i, (fit, test) in enumerate(c):
                self.assertEqual(fit[0], 168)
                self.assertLess(fit[-1] + 6, test[0])
                self.assertEqual(test[-1] + 6, ((i + 2) * 1024 if i < 2 else size) - 1)
        for t in (
            self.t * 0,
            self.t[::-1],
            self.t.astype(float),
            self.t + (self.t > 103),
        ):
            with self.assertRaises(ValueError):
                tc.analyze(t, self.x, self.y, **self.spec)
        for period, horizon in [(0, 1), (24, 25), (24, 0), (24, True), (512, 12)]:
            with self.assertRaises(ValueError):
                time_eval.windows(4096, period, horizon)
        with self.assertRaises(ValueError):
            tc.analyze(
                self.t, self.x, np.where(self.t > 123, np.nan, self.y), **self.spec
            )

    def test_features_are_prefix_invariant_including_stronger_controls(self):
        for end in (193, 601):
            for long in (False, True):
                np.testing.assert_allclose(
                    ft.control(self.y[:end], 24, long),
                    ft.control(self.y, 24, long)[:end],
                )
                for name in ft.BRANCHES:

                    def feature(n):
                        return ft.mechanism(
                            name, self.x[:n], self.y[:n], 24, long, 17.4
                        )

                    np.testing.assert_allclose(
                        feature(end), feature(None)[:end], atol=1e-12
                    )
            for k, design in time_controls.bank(self.x, self.y, 24, 6).items():
                np.testing.assert_allclose(
                    design[:end],
                    time_controls.bank(self.x[:end], self.y[:end], 24, 6)[k],
                )
        delayed = time_controls.bank(self.x, self.y, 24, 6)["delayed"]
        altered = self.x.copy()
        altered[-24:] += 300
        np.testing.assert_array_equal(
            delayed, time_controls.bank(altered, self.y, 24, 6)["delayed"]
        )

    def test_haar_and_harmonic_scaling(self):
        x = np.arange(96, dtype=float)
        d = ft.mechanism("haar", x, x, 24, False, 24)
        self.assertAlmostEqual(d[-1, 0], 1 / np.sqrt(2))
        self.assertAlmostEqual(d[-1, 1], 2.0)
        phase = ft.harmonic(np.cos(2 * np.pi * x / 24), 24, 24)
        np.testing.assert_allclose(np.linalg.norm(phase[23:], axis=1), 0.5, atol=1e-12)
        np.testing.assert_array_equal(ft.local_linear(x * 0 + 6, 3)[:, 2], 0.0)

    def test_known_signal_and_replay(self):
        self.assertEqual(len(self.pilot["folds"]), 1)
        self.assertFalse(self.pilot["contrasts"])
        self.assertNotIn("later_long", self.pilot["transfer"])
        self.assertEqual(
            self.pilot["folds"][0]["prediction_sha256"],
            self.report["folds"][0]["prediction_sha256"],
        )
        self.assertEqual(self.report["diagnostics"]["lags"]["direction"]["lag"], 6)
        self.assertTrue(self.report["contrasts"]["long.lags"]["within_series"])
        self.assertEqual(len(self.report["contrasts"]), 13)
        for f in self.report["folds"]:
            self.assertEqual(len(f["prediction_sha256"]), 14)
            slices = f["comparisons"]["long.control"]["slices"]
            for a, b in (("volatile", "calm"), ("strong_band", "weak_band")):
                self.assertEqual(slices[a]["rows"] + slices[b]["rows"], f["rows"])

    def test_pilot_rejects_changes_before_evaluating_later_outcomes(self):
        with patch.object(tc, "run_fold", wraps=tc.run_fold) as call:
            with self.assertRaisesRegex(ValueError, "Pilot input"):
                tc.analyze(self.t, self.x + 1, self.y, frozen=self.pilot, **self.spec)
            self.assertEqual(call.call_count, 0)
            wrong = copy.deepcopy(self.pilot)
            wrong["transfer"]["short_pick"] = "new"
            with self.assertRaisesRegex(ValueError, "shortlist"):
                tc.analyze(self.t, self.x, self.y, frozen=wrong, **self.spec)
            self.assertEqual(call.call_count, 1)
        y = self.y.copy()
        y[3072:] += 1.5
        after = tc.analyze(self.t, self.x, y, frozen=self.pilot, **self.spec)
        for a, b in zip(self.report["folds"][:2], after["folds"][:2]):
            self.assertEqual(a["prediction_sha256"], b["prediction_sha256"])

    def test_null_counts_and_multiplicity(self):
        self.assertIsNone(time_eval.signed_blocks(np.ones(119), 10, 0)["p"])
        self.assertEqual(time_eval.signed_blocks(np.zeros(121), 10, 1)["p"], 1.0)
        self.assertEqual(time_eval.signed_blocks(-np.ones(121), 10, 1)["unused"], 1)
        with self.assertRaises(ValueError):
            tc.adjust_panel({"abc": self.pilot})
        with self.assertRaises(ValueError):
            tc.adjust_panel({"late": dict(self.report, overrun=True)})
        pool = tc.adjust_panel({"a": self.report, "b": self.report})
        self.assertEqual(len(pool), 26)
        for v in pool:
            prior = self.report["contrasts"][v["branch"]]["p_holm"]
            self.assertGreaterEqual(v["p_holm"], prior)

    def test_diagnostics_detect_reversal_and_frequency(self):
        x = np.sin(2 * np.pi * self.t / 24)
        p = time_signals.phase(x, np.roll(x, 3), 24)
        self.assertAlmostEqual(p["period"], 24.0)
        self.assertAlmostEqual(p["windows"][0]["radians"], -np.pi / 4, delta=0.01)
        self.assertEqual(
            time_signals.diagnostics(0 * x, x, 24, 1, False)["status"], "constant half"
        )
        reverse = time_signals.lag_shapes(self.y, self.x, 1, 24)
        self.assertLess(reverse["direction"]["late"], 0)
        broken = self.y.copy()
        broken[3072:] *= -1
        self.assertLess(
            time_signals.lag_shapes(self.x, broken, 1, 24)["change"]["p_holm"], 0.05
        )
        nonlinear = time_signals.lag_shapes(self.x, np.square(self.y), 3, 24)
        self.assertLess(nonlinear["magnitude"]["p_holm"], 0.05)

    @unittest.skipUnless(find_spec("statsmodels"), "Optional I(1) diagnostic")
    def test_declared_integrated_pair(self):
        x = np.cumsum(self.x)
        self.assertTrue(time_signals.equilibrium(x, 1.5 * x + self.noise)["replicated"])
        self.assertFalse(
            time_signals.equilibrium(x, np.cumsum(self.noise))["replicated"]
        )
        self.assertEqual(time_signals.equilibrium(x, 2 * x)["status"], "degenerate")

    def test_cli_receipt_and_private_paths(self):
        cli = ArgumentParser()
        tc.bind(cli.add_subparsers())
        with tempfile.TemporaryDirectory() as d:
            data, path = Path(d) / "data.csv", Path(d) / "pilot.json"
            frame = pd.DataFrame(dict(t=self.t, x=self.x, y=self.y))
            frame.iloc[:2048].to_csv(data, index=False)

            def run(dest, *args):
                cmd = [
                    "timecheck",
                    str(data),
                    str(dest),
                    "--source",
                    "x",
                    "--target",
                    "y",
                    "--tick",
                    "t",
                    "--period",
                    "24",
                    "--horizon",
                    "6",
                    *args,
                ]
                with patch("builtins.print"):
                    tc.main(cli.parse_args(cmd))

            run(path, "--pilot-only")
            self.assertNotIn(str(data), path.read_text())
            receipt = seal.sha(path)
            frame.to_csv(data, index=False)
            with self.assertRaisesRegex(ValueError, "receipt"):
                run(
                    data.parent / "unused.json",
                    "--frozen",
                    str(path),
                    "--expect",
                    "0" * 64,
                )
            with self.assertRaisesRegex(ValueError, "unused"):
                run(path)
            full = path.with_name("full.json")
            run(full, "--frozen", str(path), "--expect", receipt)
            self.assertEqual(json.loads(full.read_bytes())["frozen_receipt"], receipt)
