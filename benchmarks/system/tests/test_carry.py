"""Accounting and time boundaries in the exit panel."""

import unittest
import numpy as np
from ml_system.auto.carry import HOUR as H, long_mark, reconcile
from benchmarks.system.auto.expiry.study import forecast


class Carry(unittest.TestCase):
    def setUp(self):
        self.m = {i * H: 100 + i for i in range(25)}
        self.f = [
            (0, 8, 0),
            (8 * H + 3, 8, 0.01),
            (12 * H, 4, -0.01),
            (16 * H, 4, 0),
            (20 * H, 4, 0),
            (24 * H, 4, 0.02),
        ]

    def test_notional_and_changing_intervals(self):
        a = long_mark(self.m, self.f, H, 15 * H)
        self.assertAlmostEqual(a["debit"], (108 - 112) * 0.01 / 101)
        self.assertAlmostEqual(a["net"], (115 - 101 + 0.04) / 101)
        self.assertEqual(a["max_offset_ms"], 3)
        self.assertEqual(a["count"], 2)
        b = long_mark(self.m, self.f, H, 15 * H, haircut=0.1)
        self.assertAlmostEqual(a["net"] - b["net"], 0.1 * 115 / 101)
        self.assertEqual(b["boundary_events"], 0)

    def test_boundaries(self):
        a = long_mark(self.m, self.f, 12 * H, 24 * H)
        self.assertEqual(a["boundary_events"], 2)
        self.assertAlmostEqual(a["debit"], 0.02 * 124 / 112)
        for f in (
            self.f[:2] + self.f[3:],
            self.f[1:],
            self.f[:2],
            self.f[:2] + self.f[1:],
        ):
            with self.assertRaises(ValueError):
                long_mark(self.m, f, H, 21 * H)
        del self.m[5 * H]
        with self.assertRaises(ValueError):
            long_mark(self.m, self.f, H, 21 * H)

    def test_tape_and_candles(self):
        raw = [(300, 10, 8, 40), (302, 11, 7, 10), (302, 12, 7, 5), (308, 13, 8, 40)]
        a = [(302, 11, 12, 7, 15)]
        report = reconcile(raw, a, 300, 2)
        self.assertEqual(report["unpaired"], 2)
        self.assertEqual(report["unpaired_prices"], 1)
        self.assertTrue(report["agrees_with_candles"])
        self.assertEqual(report["last_ms"], 8)
        self.assertFalse(reconcile(raw, a, 300, 3)["agrees_with_candles"])
        for bad in (
            a + a,
            [(302, 11, 12, 7, 8)],
            [(302, 11, 14, 7, 15)],
            [(302, 11, 12, 8, 15)],
        ):
            with self.assertRaises(ValueError):
                reconcile(raw, bad, 300, 2)

    def test_cutoff(self):
        v = np.random.default_rng(42).uniform(1, 2, (10, 65))
        data = [{i * H: k for i, k in enumerate(r)} for r in v]
        first = forecast(data, 60 * H, 0)
        data[4][61 * H] = 100000
        self.assertEqual(first, forecast(data, 60 * H, 0))
        data[4][60 * H] = 0
        with self.assertRaises(ValueError):
            forecast(data, 60 * H, 0)
