"""Nonnegative variance forecasts on a calendar with missing observations."""

import unittest
import numpy as np
from examples.research import forward_variance as fv
from ml_system.auto.precision_mix import blend, precision_weight, loss

M = fv.MINUTE
T = 1000 * M


def bars():
    return [
        [
            T + (i - fv.N) * M,
            101,
            103,
            98,
            100 + (i % 3),
            2,
            T + (i - fv.N + 1) * M - 1,
            0,
            9,
            0,
            0,
            0,
        ]
        for i in range(fv.N)
    ]


class Forward(unittest.TestCase):
    def test_optimum_against_grid_and_boundaries(self):
        rows = [(0, 20, 30, 3.0, 1.0, 7.0), (3, 25, 48, 2.0, 4.0, 6.0)]
        w = precision_weight(rows, 49)

        def objective(v):
            return (
                sum(loss(y, blend(a, b, v)) for _, _, _, y, a, b in rows)
                + 3 * (v - 0.5) ** 2
            )

        self.assertLessEqual(
            objective(w), min(objective(i / 1000) for i in range(1001))
        )
        self.assertEqual(precision_weight([], 10), 0.5)
        self.assertEqual(precision_weight(rows, 48), precision_weight(rows[:1], 48))
        self.assertEqual(
            precision_weight(rows[::-1], 50, window=1), precision_weight(rows[1:], 50)
        )
        self.assertEqual(precision_weight([(0, 2, 3, 200.0, 1.0, 3.0)], 4), 1.0)
        self.assertEqual(precision_weight([(0, 2, 3, 200.0, 3.0, 1.0)], 4), 0.0)
        with self.assertRaises(ValueError):
            precision_weight(rows * 2, 50)
        with self.assertRaises(ValueError):
            precision_weight([(1, 3, 2, 0.0, 0.0, 1.0)], 5)
        with self.assertRaises(ValueError):
            loss(1.0, 0.0)
        self.assertEqual(loss(0.0, 1.0), 0.0)

    def test_gap_and_unfinished_minute(self):
        rows = bars()
        for bad in [rows[:-1], [rows[0]] + rows[:-1], rows[::-1]]:
            with self.assertRaises(ValueError):
                fv.parse(bad, T)
        rows[-1][6] += 1
        with self.assertRaises(ValueError):
            fv.parse(rows, T)

    def test_target_alignment(self):
        a = fv.parse(bars(), T)
        x, y, _ = fv.features(a)
        for i in [0, 2, len(y) - 1]:
            k = i + max(fv.WINDOWS)
            self.assertAlmostEqual(
                y[i], fv.variation(a[k + 1 : k + 7, 0]).sum(), places=6
            )
        self.assertAlmostEqual(y[-1], fv.realized(a, 6), places=6)
        with self.assertRaises(ValueError):
            fv.realized(a, 5)
        b = a.copy()
        b[130:, :] *= 2
        np.testing.assert_array_equal(x[:10], fv.features(b)[0][:10])

    def test_no_late_backfill_and_exact_replay(self):
        book = fv.ForwardBook(T, 3)
        copy = fv.ForwardBook(T, 3)
        a = fv.parse(bars(), T)
        for i in range(5):
            t = book.cutoff
            row = book.prepare(a, t + 15) if i != 1 else dict(origin=t, error="miss")
            if i == 1:
                self.assertFalse(book.resolved)
            if i == 2:
                self.assertEqual(set(row["labels"]), {str(T)})
                self.assertNotEqual(row["weight"], 0.5)
            if i == 3:
                self.assertFalse(row["labels"])
            issue = t + (M if i == 2 else 123)
            book.commit(row, issue)
            copy.commit(row, issue)
        self.assertEqual(book.summary(), copy.summary())
        self.assertEqual(book.summary()["paired"], 1)
        self.assertEqual(book.summary()["missed"], dict(miss=1, late=1))
        self.assertEqual(book.summary()["coverage"], 1 / 3)
        with self.assertRaises(ValueError):
            book.commit(row, issue)
        with self.assertRaises(ValueError):
            book.commit(dict(origin=book.cutoff, labels={str(T): 3}), book.cutoff + 1)

    def test_positive_on_flat_history(self):
        a = fv.parse(bars(), T)
        a[:, 0] = 100.0
        values, w = fv.predict(a, [], T)
        self.assertEqual(w, 0.5)
        self.assertTrue(all(v > 0 for v in values.values()))
