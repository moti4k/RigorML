import contextlib
import hashlib
import io
import json
from pathlib import Path
import unittest
from types import SimpleNamespace

import numpy as np

from ml_system.auto.queue_evidence import TokenTape
from ml_system.auto import queue_report as report

EXAMPLE = Path(__file__).parents[1] / "auto/passive_queue/example.json"


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(EXAMPLE.read_text())

    def study(self, prints=None, books=None):
        rows = self.data["prints"] if prints is None else prints
        return TokenTape(
            self.data["books"] if books is None else books,
            [r[:5] for r in rows],
            [r[5] for r in rows],
        ).replay(
            self.data["decisions"], size=5, delay_ms=500, ttl_ms=3000, mark_ms=5000
        )

    def test_partial_and_unknown_have_distinct_denominators(self):
        s = self.study()
        np.testing.assert_allclose(s.quantity(), [5, 2, 0, np.nan])
        np.testing.assert_allclose(s.quantity("half"), [5, 5, 0, np.nan])
        np.testing.assert_allclose(s.quantity("none"), [5, 5, 0, np.nan])
        np.testing.assert_allclose(s.quantity(strict=True), [0, 2, 0, np.nan])
        r = report.audit(self.data)
        self.assertEqual(
            (r["scheduled"], r["moved"], r["unknown"], r["discarded_prints"]),
            (4, 1, 1, 1),
        )
        self.assertFalse(r["execution_demonstrated"])
        f = r["scenarios"]["full"]
        self.assertEqual(
            (f["complete"], f["partial"], f["zero"], f["quantity"]), (1, 1, 1, 7)
        )
        self.assertAlmostEqual(f["quantity_bid_change"], (-2 * 5 + 1 * 2) / 700)
        self.assertEqual(f["quantity_bid_bounds"][0], f["quantity_bid_bounds"][1])

    def test_clock_edges_exact_price_side_and_duplicates(self):
        rows = [
            [1000, 900, 48, 40, -1, "past"],
            [1650, 1500, 48, 40, -1, "at_start"],
            [1670, 1550, 49, 40, -1, "different"],
            [1680, 1660, 48, 40, 1, "other_side"],
            [1750, 1740, 48, 40, -1, "ambiguous"],
            [1750, 1740, 48, 2, -1, "ambiguous"],
            [1900, 2000, 48, 40, -1, "inversion"],
            [4500, 4500, 48, 15, -1, "end"],
            [4501, 4499, 48, 40, -1, "late"],
            [4600, 4550, 48, 50, -1, "end"],
        ]
        for tape in (rows, rows[::-1]):
            s = self.study(prints=tape)
            self.assertEqual(s.observed_volume[0], 15)
            self.assertEqual(s.quantity()[0], 5)
            self.assertFalse(s.known[1:].any())

    def test_gap_cannot_silently_become_zero(self):
        self.assertTrue(np.isnan(self.study(prints=[]).quantity()).all())
        self.assertTrue(
            np.isnan(self.study(prints=self.data["prints"][:2]).quantity()).all()
        )
        s = self.study(books=self.data["books"] + [[1490, 1480, 0, 1, 49, 2]])
        self.assertTrue(np.isnan(s.quantity()[0]))

    def test_snapshot_ties_reversal_and_future(self):
        b = self.data["books"]
        a = self.study(books=b + [[1000, 950, 45, 2, 51, 2]])
        self.assertEqual(a.decision.bid[0], 48)
        self.assertFalse(self.study(books=b + [[1400, 1390, 46, 3, 51, 2]]).known[0])
        self.assertFalse(self.study(books=b + [[1410, 1230, 48, 1, 50, 5]]).known[0])
        self.assertEqual(
            self.study(books=b + [[1400, 1390, 48, 10, 50, 18]]).quantity()[0], 5
        )

    def test_missing_marks_use_quantity_bounds(self):
        self.data["books"].pop(3)
        f = report.audit(self.data)["scenarios"]["full"]
        self.assertIsNone(f["complete_bid_change"])
        self.assertEqual(f["marked_quantity"], 2)
        np.testing.assert_allclose(
            f["quantity_bid_bounds"], [(-48 * 5 + 2) / 700, (52 * 5 + 2) / 700]
        )

    def test_half_rounds_up_and_values_are_monotone(self):
        self.data["books"][1][3] = 11
        s = self.study()
        self.assertEqual(s.quantity()[0], 4)
        self.assertTrue((s.quantity("half")[s.known] >= s.quantity()[s.known]).all())
        self.assertTrue(
            (s.quantity("none")[s.known] >= s.quantity("half")[s.known]).all()
        )
        self.assertRaises(ValueError, s.quantity, "unlimited")

    def test_validation(self):
        for delta in [
            dict(decisions=[4, 4]),
            dict(ttl_ms=0),
            dict(delay_ms=-1),
            dict(size=1.5),
            dict(mark_ms=3000),
            dict(decisions=[True]),
            dict(payout_ticks=20),
            dict(max_age_ms=-1),
            dict(prints=[[1, 1, 1, 1, 0, "x"]]),
            dict(books=[[1, 1, 42, 3, 45]]),
            dict(extra=1),
        ]:
            with self.assertRaises(ValueError):
                report.audit(dict(self.data, **delta))
        with self.assertRaises(ValueError):
            json.loads('{"field":1,"field":2}', object_pairs_hook=report.unique)

    def test_command_receipt(self):
        h = hashlib.sha256(EXAMPLE.read_bytes()).hexdigest()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            report.main(SimpleNamespace(file=EXAMPLE, expect=h))
        self.assertEqual(json.loads(out.getvalue())["input_sha256"], h)
        self.assertRaises(
            ValueError, report.main, SimpleNamespace(file=EXAMPLE, expect="0" * 64)
        )

    def test_random_replay_against_direct_sums(self):
        rng = np.random.default_rng(907)
        b = [
            [int(t), int(t), 48, int(q), 50, 4]
            for t, q in zip(range(0, 10000, 25), rng.integers(1, 12, 400), strict=True)
        ]
        tape = []
        for t in rng.integers(50, 9800, 700):
            tape.append(
                [
                    int(t),
                    int(t - rng.integers(0, 50)),
                    int(rng.integers(47, 50)),
                    int(rng.integers(1, 10)),
                    int(rng.choice([-1, 1])),
                ]
            )
        ids = list(map(str, range(len(tape))))
        d = np.arange(100, 9000, 70)
        x = TokenTape(b, tape, ids).replay(
            d, size=7, delay_ms=120, ttl_ms=280, mark_ms=700
        )
        for i, k in enumerate(d):
            count = sum(
                q
                for r, s, p, q, side in tape
                if k + 120 < s <= r <= k + 400 and p == 48 and side < 0
            )
            ahead = [z for z in b if z[0] < k + 120][-1][3]
            for label, quantity in [
                ("none", 0),
                ("half", (ahead + 1) // 2),
                ("full", ahead),
            ]:
                self.assertEqual(x.quantity(label)[i], min(7, max(0, count - quantity)))


class DepthRevisionTests(unittest.TestCase):
    def compare(self, **kw):
        from ml_system.auto.queue_evidence import depth_revision

        params = dict(
            volume=[12, 10, 14, 9],
            size=5,
            arrival_ms=[15, 25, 35, 45],
            snapshot=[
                [10, 9, 47, 7],
                [20, 19, 49, 9],
                [30, 29, 53, 3],
                [40, 39, 48, 8],
            ],
            update=[
                [13, 12, 47, 10],
                [24, 21, 49, 4],
                [32, 31, 53, 5],
                [42, 41, 48, 7],
            ],
        )
        return depth_revision(**dict(params, **kw))

    def test_equal_totals_can_hide_changed_labels(self):
        r = self.compare()
        self.assertEqual((r["original_complete"], r["revised_complete"]), (2, 2))
        self.assertEqual((r["lost"], r["added"], r["unchanged_complete"]), (1, 1, 1))
        self.assertEqual(
            (r["quantity_changed"], r["original_units"], r["revised_units"]),
            (3, 12, 14),
        )

    def test_exclude_changed_price_and_noncontemporaneous_reports(self):
        for row in [
            [15, 14, 47, 2],
            [13, 9, 47, 2],
            [10, 10, 47, 2],
            [13, 12, 48, 2],
            [13, 12, 47, 0],
            [12, 13, 47, 2],
        ]:
            with self.assertRaises(ValueError):
                self.compare(
                    update=[row, [24, 21, 49, 4], [32, 31, 53, 5], [42, 41, 48, 7]]
                )
        for kw in [dict(volume=[1]), dict(size=True), dict(arrival_ms=[1, 2, 3])]:
            with self.assertRaises(ValueError):
                self.compare(**kw)
