import unittest

import numpy as np
import pandas as pd
from ml_system.auto import passive, receipt_clock
from ml_system.auto.seal import load
from benchmarks.system.auto.history import replay as history
from benchmarks.system.auto.passive import replay


class Volume(unittest.TestCase):
    def setUp(self):
        t = np.arange(0, 8_000_001, 100_000, dtype=np.int64)
        self.book = pd.DataFrame(
            dict(zip(receipt_clock.REQUIRED, [t, t, 100.0, 100.5, 4.0, 1.0]))
        )
        self.prints = pd.DataFrame(
            dict(
                agg_trade_id=np.arange(8),
                transact_time=[0, 2350, 2351, 2500, 2500, 3250, 3251, 8000],
                price=[100.0, 100.0, 99.0, 100.0, 100.0, 100.0, 100.0, 100.0],
                quantity=[8.0, 8.0, 8.0, 2.0, 8.0, 2.01, 8.0, 8.0],
                is_buyer_maker=[True, True, True, True, False, True, True, True],
            )
        )

    def run_case(self, opposite=False):
        book = receipt_clock.Replay(self.book)
        orders = passive.proposals(book, np.array([2_000_000]), opposite=opposite)
        return passive.label(book, passive.Tape(self.prints), orders, 0.01).iloc[0]

    def test_equal_times_interval_price_side_and_exact_threshold(self):
        row = self.run_case()
        self.assertEqual(row.hit, 1)
        self.assertEqual(row.crossed_volume, 4.01)
        self.assertEqual(self.run_case(True).hit, 0)
        self.prints.loc[5, "quantity"] = 2.0
        row = self.run_case()
        self.assertEqual(row.optimistic, 1)
        self.assertEqual(row.hit, 0)
        self.prints.loc[4, "price"] = 100.5
        self.assertEqual(self.run_case(True).hit, 1)

    def test_clock_precedes_label(self):
        old = self.run_case()
        self.book.loc[20, "local_timestamp"] = 2_100_000
        self.book.loc[20:, "bids[0].price"] = 99.0
        new = self.run_case()
        self.assertEqual(new.limit, old.limit)
        self.assertEqual(new.age_ms, 100.0)
        self.assertEqual(new.hit, 0)
        self.assertEqual(new.unchanged, 0)
        self.book.loc[25, "asks[0].price"] = 98.0
        self.assertTrue(np.isnan(self.run_case().hit))

    def test_missing_mark_survives_and_future_cannot_change_inputs(self):
        old = self.run_case()
        self.book = self.book.iloc[:40].copy()
        self.book.loc[21:, "bids[0].amount"] = 6.0
        row = self.run_case()
        np.testing.assert_array_equal(old[passive.FEATURES], row[passive.FEATURES])
        self.assertEqual(row.hit, 0)
        self.assertTrue(np.isnan(row.move_bps))
        self.prints = self.prints.iloc[:5]
        self.assertTrue(np.isnan(self.run_case().hit))

    def test_check_archive(self):
        for k, v in (("price", -1.0), ("transact_time", 1), ("agg_trade_id", 31)):
            frame = self.prints.copy()
            frame.loc[2, k] = v
            with self.assertRaises(ValueError):
                passive.Tape(frame)
        with self.assertRaises(ValueError):
            passive.Tape(self.prints.astype({"is_buyer_maker": str}))

    def test_reconstruct_both_reports(self):
        v = load(replay.HERE / "results.json", replay.REPORT)
        self.assertEqual(replay.verify(v)["scenarios"]["signal-250"]["hits"], 63)
        r = load(history.HERE / "report.json", history.REPORT)
        self.assertEqual(history.verify(r)["fits"], 176)
        r["panels"]["local-181"]["scores"]["uci-336"]["candidate"]["score"] = 0
        with self.assertRaisesRegex(ValueError, "two-fit"):
            history.verify(r)
