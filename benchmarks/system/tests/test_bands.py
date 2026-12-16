"""Known values, clock isolation and reporting delay for the interval audit."""

import unittest
import numpy as np
from ml_system.auto.bands import audit, intervals, radius


def sample():
    return [[t, float(x + t), float(x)] for t in range(10) for x in range(12)]


def run(rows, **kw):
    return audit(rows, start=4, window=2, block=2, draws=400, **kw)


class ForecastTest(unittest.TestCase):
    def test_exact_rank(self):
        self.assertEqual(radius(np.arange(9)), 8)
        self.assertEqual(radius(np.arange(19)), 17)
        with self.assertRaises(ValueError):
            radius(np.arange(8))

    def test_delay_and_causality(self):
        t, y, p = np.array(sample()).T
        t = t.astype(int)
        for delay in (1, 2, 3):
            cutoff, fixed, widths = intervals(t, y - p, 4, 2, delay)
            self.assertEqual(cutoff, 12 * (5 - delay))
            self.assertEqual(fixed, 4 - delay)
            self.assertTrue(np.array_equal(widths, t[t >= 4] - delay))
            shifted = y - p
            shifted[t >= 6] += 300
            _, _, fresh = intervals(t, shifted, 4, 2, delay)
            self.assertTrue(
                np.array_equal(widths[: 12 * (2 + delay)], fresh[: 12 * (2 + delay)])
            )
            self.assertNotEqual(widths[-1], fresh[-1])

    def test_score_and_group_variance(self):
        rows = sample()
        r = run(rows)
        full = r["check"]["all"]
        self.assertEqual(full["fixed"]["score"], 76)
        self.assertEqual(full["rolling"]["score"], 31)
        self.assertEqual(full["rolling"]["coverage"], 0)
        self.assertEqual(r["score_reduction"]["mean"], 45)
        for t in (4, 5, 6, 7, 8, 9):
            rows[12 * t + 11][1] += 3
        s = run(rows)["check"]
        self.assertEqual(s["high"]["n"], 6)
        self.assertGreater(s["between"], 0)
        self.assertAlmostEqual(s["within"] + s["between"], s["all"]["variance"])

    def test_empty_tail_and_ties(self):
        rows = [[t, 1, 1] for t, y, p in sample()]
        s = run(rows)
        self.assertIsNone(s["check"]["high"])
        self.assertEqual(s["check"]["all"]["fixed"]["coverage"], 1)
        self.assertEqual(s["score_reduction"]["percentiles"], [0.0, 0.0])

    def test_missing_and_invalid(self):
        for rows in (
            [],
            sample()[12:],
            sample()[:24] + sample()[36:],
            sample()[::-1],
            sample() + [[9, float("nan"), 1]],
            sample() + [[9, 1, False]],
        ):
            with self.assertRaises(ValueError):
                run(rows)
        with self.assertRaises(ValueError):
            run(sample(), delay=4)

    def test_unequal_batches(self):
        rows = sample()[:-3]
        a = run(rows)
        self.assertEqual(a, run(rows))
        fixed, rolling = [
            a["check"]["all"][name]["score"] for name in ("fixed", "rolling")
        ]
        self.assertAlmostEqual(a["score_reduction"]["mean"], fixed - rolling)

    def test_strata(self):
        rows = [
            [t, x + (50 if x >= 90 else 1), x] for t in range(10) for x in range(100)
        ]
        r = audit(rows, start=4, window=4, block=2, draws=400, condition=True)
        self.assertEqual(r["conditioning"]["fallback_rows"], 0)
        self.assertEqual(r["check"]["high"]["conditioned"]["mean_width"], 100)
        self.assertEqual(r["check"]["rest"]["conditioned"]["mean_width"], 2)
        r = audit(rows, start=4, window=3, block=2, draws=400, condition=True)
        self.assertEqual(r["conditioning"]["fallback_rows"], 60)
        self.assertEqual(
            r["check"]["high"]["conditioned"], r["check"]["high"]["rolling"]
        )
