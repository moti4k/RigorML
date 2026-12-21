"""Paired loss identities, calendar gaps and transformation controls."""

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ml_system.auto import forecast_value as fv


class ForecastValue(unittest.TestCase):
    def test_calendar_hac_independent_formula(self):
        days = np.array([1, 1, 2, 4, 5, 6, 6, 8, 9, 10, 14, 18, 19, 21, 25, 30])
        d = np.arange(len(days)) / 13 - 1
        stats = fv.compare_days(days, d)
        self.assertEqual(stats["missing_calendar_days"], 16)
        stamps = np.unique(days)
        for width in (1, 3, 7):
            v = 0
            for i, di in enumerate(days):
                for j, dj in enumerate(days):
                    v += (
                        (d[i] - d.mean())
                        * (d[j] - d.mean())
                        * max(0, 1 - abs(di - dj) / width)
                    )
            se = np.sqrt(v * len(stamps) / (len(stamps) - 1)) / len(d)
            self.assertAlmostEqual(stats["bartlett"][str(width)]["se"], se)
        drops = [d[days != g].mean() for g in stamps]
        np.testing.assert_allclose(
            stats["leave_one_day_range"], [min(drops), max(drops)]
        )

    def test_no_independent_ticks(self):
        r = fv.compare_days([1] * 100, [2] * 100)
        self.assertIsNone(r["leave_one_day_range"])
        self.assertIsNone(r["bartlett"]["1"])
        a = fv.compare_days(range(1, 17), range(16))
        b = fv.compare_days(np.repeat(range(1, 17), 10), np.repeat(range(16), 10))
        for key, value in a["bartlett"].items():
            self.assertAlmostEqual(value["se"], b["bartlett"][key]["se"])
            np.testing.assert_allclose(
                value["normal_95"], b["bartlett"][key]["normal_95"], rtol=1e-14
            )
            self.assertEqual(
                value["lagged_day_pairs"], b["bartlett"][key]["lagged_day_pairs"]
            )

    def test_threshold_decomposition(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, size=200)
        a, b = rng.uniform(size=(2, len(y)))
        stats = fv.evaluate(np.arange(1, len(y) + 1), y, a, b, "binary")["candidate"]
        self.assertAlmostEqual(
            sum(x["contribution"] for x in stats["thresholds"]),
            np.mean((b - y) ** 2 - (a - y) ** 2),
        )
        part = fv.threshold_loss(
            np.array([1, 0, 0, 1]), np.array([0.1, 0.2, 0.9, 1]), 0.1, 0.25
        )
        np.testing.assert_allclose(part, [0.9**2 - 0.75**2, 0.03, 0.25**2 - 0.1**2, 0])
        self.assertTrue(stats["mixed_threshold_preferences"])

    def test_projection_may_hurt_original(self):
        r = fv.evaluate([1, 2], [1, 0], [0.5, 0.5], [1, 0], "binary", [1, 0])
        self.assertEqual(r["candidate"]["candidate_loss"], 0)
        self.assertEqual(r["symmetry"]["projected_vs_original"]["delta"], 0.25)
        self.assertEqual(r["symmetry"]["reduction_vs_mean_of_views"], 0.25)

    def test_swap_covariance(self):
        y = np.array([-2.0, 1.0, 0.0])
        a = np.array([-3.0, 1.0, 1.0])
        b = np.array([2.0, -1.0, 1.0])
        r = fv.evaluate([1, 2, 3], y, y, a, "signed", b)
        mirror = fv.evaluate([1, 2, 3], -y, -y, b, "signed", a)
        self.assertEqual(r["symmetry"]["projected"], mirror["symmetry"]["projected"])
        self.assertAlmostEqual(r["symmetry"]["projected"]["candidate_loss"], 0.25 / 3)
        self.assertNotIn("thresholds", r["candidate"])
        same = fv.evaluate([1, 2, 3], y, y, a, "signed", -a)
        self.assertEqual(same["symmetry"]["projected_vs_original"]["delta"], 0)

    def test_input_guards(self):
        for inputs in [
            ([1], [1], [2], [0]),
            ([0], [1], [1], [1]),
            ([1], [1], [], [0.2]),
            ([1], [1], [1], [float("inf")]),
            ([1], [0.5], [1], [1]),
            ([1.0], [1], [1], [1]),
            ([1], [1], [1, 1], [1]),
            ([1], [False], [1], [1]),
        ]:
            with self.assertRaises(ValueError):
                fv.evaluate(*inputs, "binary")
        for raw in [
            b"",
            b"id,date,target,reference,candidate\na,2026-02-29,1,0,0",
            b"id,date,target,reference,candidate\na,2026-02-01,1,0,0\na,2026-02-02,1,0,0",
        ]:
            with self.assertRaises(ValueError):
                fv.read(raw, "binary")

    def test_cli_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "inputs.csv"
            p.write_text(
                "id,date,target,reference,candidate,swapped\nsensitive,2025-01-03,1,.6,.7,.2\n"
            )
            args = argparse.Namespace(
                file=p, kind="binary", expect=hashlib.sha256(p.read_bytes()).hexdigest()
            )
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                fv.main(args)
            self.assertNotIn("sensitive", buf.getvalue())
            self.assertEqual(json.loads(buf.getvalue())["input_sha256"], args.expect)
            args.expect = "bad"
            with self.assertRaises(ValueError):
                fv.main(args)
