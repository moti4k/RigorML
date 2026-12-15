"""Causal tape alignment and the matched, previously reviewed ETH comparison."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from benchmarks.system.auto import prints, review
from ml_system.auto import join, trades
from ml_system.auto.seal import load, sha


class SignedVolume(unittest.TestCase):
    def setUp(self):
        self.depth = pd.DataFrame(
            dict(
                session=[1] * 5 + [2] * 2,
                segment=[1, 1, 1, 2, 2, 1, 1],
                ms=np.arange(100, 800, 100),
                bid=99.0,
                ask=101.0,
                bid_size=2.0,
                ask_size=6.0,
            )
        )
        self.raw = pd.DataFrame(
            dict(
                agg_trade_id=np.arange(9),
                transact_time=[0, 50, 149, 150, 151, 350, 450, 550, 650],
                quantity=[1.0, 9.0, 2.0, 3.0, 5.0, 8.0, 1.0, 7.0, 6.0],
                is_buyer_maker=[False, False, True, False, True, False, True, True, False],
            )
        )
        self.opts = dict(lag_ms=50, start_ms=0, stop_ms=651)

    def test_exact_join_and_prefix(self):
        x = trades.incremental(self.depth, self.raw, **self.opts)
        np.testing.assert_array_equal(x, [0, 1, -5, 0, -1, 0, 6])
        self.raw.loc[self.raw.transact_time > 150, "quantity"] *= 500
        np.testing.assert_array_equal(trades.incremental(self.depth, self.raw, **self.opts)[:2], x[:2])

    def test_missing_and_invalid_records(self):
        for tape in (
            self.raw.iloc[::-1],
            self.raw.drop(4),
            self.raw.assign(is_buyer_maker="false"),
            self.raw.assign(quantity=np.nan),
            self.raw.assign(quantity=-1),
        ):
            with self.assertRaises(ValueError):
                trades.incremental(self.depth, tape, **self.opts)
        for setting in (dict(stop_ms=650), dict(lag_ms=-1), dict(start_ms=10)):
            with self.assertRaises(ValueError):
                trades.incremental(self.depth, self.raw, **dict(self.opts, **setting))

    def test_output_and_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b, c = (root / v for v in ("book.csv", "trades.csv", "result.parquet"))
            self.depth.to_csv(a, index=False)
            self.raw.to_csv(b, index=False)
            receipt = join.join(a, b, c, **self.opts)
            seal = load(c.with_suffix(".parquet.join.json"), receipt)
            self.assertEqual(seal["output"], sha(c))
            np.testing.assert_array_equal(pd.read_parquet(c).signed_volume, [0, 1, -5, 0, -1, 0, 6])
            with self.assertRaises(ValueError):
                join.join(a, b, c, **self.opts)

    def test_unchanged_controls_and_coverage(self):
        x = json.loads((prints.HERE / "results.json").read_bytes())["audit"]["ETHUSDT"]
        y = json.loads(json.dumps(x))
        self.assertFalse(prints.contrast(x, y)["keep"])
        y["sessions"][0]["scores"]["linear"]["actions"] = 2
        with self.assertRaisesRegex(ValueError, "control"):
            prints.contrast(x, y)
        y["sessions"][0]["matched"] -= 1
        with self.assertRaisesRegex(ValueError, "Coverage"):
            prints.contrast(x, y)

    def test_trade_report(self):
        s = review.chart()["prints"]
        self.assertEqual(s["selected"], "flat")
        self.assertEqual(s["joined"], 11971830)
        self.assertAlmostEqual(s["delta"], np.mean([b - a for a, b in s["daily"]]))
        self.assertEqual(s["wins"], sum(b > a for a, b in s["daily"]))
        self.assertTrue(all(max(pair) < 0 for pair in s["daily"]))
        self.assertLess(s["after"]["stress_fee_bps"], s["before"]["stress_fee_bps"])
