"""Differentiate exchange timestamps from the decision maker's observed data."""

import json
import unittest
import numpy as np
import pandas as pd
from ml_system.auto.receipt_clock import Replay
from benchmarks.system.auto.receipt import evaluate


class Availability(unittest.TestCase):
    def setUp(self):
        time = np.arange(0, 51_000_000, 100_000, dtype=np.int64)
        self.book = pd.DataFrame(dict(timestamp=time, local_timestamp=time + 10_000))
        for k, price, size in (("asks", 101.0, 1.0), ("bids", 100.0, 10.0)):
            self.book[k + "[0].price"] = price
            self.book[k + "[0].amount"] = size

    def test_receipt_not_exchange(self):
        self.book.loc[100, "asks[0].amount"] = 100.0
        at = np.array([10000000, 10009999, 10010000])
        r = Replay(self.book)
        np.testing.assert_array_equal(r.actions(at)[2], [1, 1, -1])
        np.testing.assert_array_equal(r.actions(at, False)[2], [-1, -1, -1])
        for length in (101, 102, 300):
            np.testing.assert_array_equal(Replay(self.book.iloc[:length]).actions(at)[2], [1, 1, -1])

    def test_alignment_and_spread(self):
        result = Replay(self.book).evaluate()
        self.assertEqual(result["scheduled"], 5)
        self.assertEqual(result["matched"], 4)
        scores = result["scores"]
        self.assertEqual(scores["received"]["unresolved"], 1)
        self.assertEqual(scores["flat"]["net_bps"], 0)
        self.assertAlmostEqual(scores["received"]["gross_bps"], -10000 / 100.5)
        self.assertAlmostEqual(scores["received"]["net_bps"], -10000 / 100.5 - 1)
        self.assertAlmostEqual(scores["received"]["stress_bps"], -10000 / 100.5 - 4)
        self.assertEqual(scores["received"]["net_bps"], scores["opposite"]["net_bps"])

    def test_missing_and_reordered_and_crossed(self):
        r = Replay(self.book.drop(index=range(103, 115))).evaluate()
        self.assertEqual(r["matched"], 3)
        self.book.loc[100, "bids[0].price"] = 102
        self.assertFalse(Replay(self.book).actions(np.array([10050000]))[1][0])
        self.book.loc[12, "local_timestamp"] = 0
        with self.assertRaises(ValueError):
            Replay(self.book)

    def test_no_later_quotes_even_if_receive_clock_is_fast(self):
        self.book.loc[1:, "local_timestamp"] -= 20000
        taken, valid, _ = Replay(self.book).actions(np.array([9999999]))
        self.assertTrue(valid[0])
        self.assertEqual(taken[0], 99)

    def test_actual_panel(self):
        report = json.loads((evaluate.ROOT / "results.json").read_bytes())
        self.assertEqual(report["design"], evaluate.design())
        self.assertEqual(report["summary"], evaluate.summarize(report["rows"]))
        for row in report["rows"].values():
            self.assertLessEqual(row["matched"], row["common_history"])
            self.assertGreater(row["scores"]["received"]["mid_bps"], 0)
            self.assertLess(row["scores"]["received"]["net_bps"], 0)
            self.assertEqual(row["scores"]["flat"]["actions"], 0)
