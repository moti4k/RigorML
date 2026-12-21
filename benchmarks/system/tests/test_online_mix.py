import unittest

import numpy as np

from ml_system.auto.online_mix import replay_mix


class OnlineMixTests(unittest.TestCase):
    def run_pair(self, target, **kw):
        cfg = dict(
            window_ms=[0, 0, 10, 20, 30],
            decision_ms=[0, 1, 11, 21, 33],
            end_ms=[3, 5, 15, 25, 38],
            reported_ms=[20, 7, 16, 29, 39],
            gap_ms=5,
        )
        return replay_mix(target, np.zeros(5), np.ones(5), **dict(cfg, **kw))

    def test_strict_cut_and_late_report(self):
        r = self.run_pair([1, 0, 1, 1, 0])
        np.testing.assert_array_equal(r.eligible, [0, 0, 1, 3])
        np.testing.assert_allclose(r.weights, [0, 0, 0, 2 / 3])
        np.testing.assert_array_equal(r.selected, [0, 0, 0, 0, 1])

    def test_future_changes_and_ties(self):
        a = self.run_pair([1, 0, 1, 1, 1], gap_ms=0, reported_ms=[7, 7, 16, 29, 39])
        b = self.run_pair([1, 0, 0, 0, 0], gap_ms=0, reported_ms=[7, 7, 16, 29, 39])
        np.testing.assert_allclose(a.blended[:3], b.blended[:3])
        self.assertEqual(a.blended[2], 0.5)
        self.assertEqual(a.selected[2], 0)

    def test_against_unsorted_explicit_regression(self):
        rng = np.random.default_rng(349)
        start = rng.integers(0, 50, 500) * 100
        decision = start + rng.integers(0, 100, len(start))
        end = decision + rng.integers(1, 150, len(start))
        known = end + rng.integers(1, 500, len(start))
        y, a, b = rng.normal(size=(3, len(start)))
        r = replay_mix(
            y,
            a,
            b,
            window_ms=start,
            decision_ms=decision,
            end_ms=end,
            reported_ms=known,
            gap_ms=145,
        )
        for i, t in enumerate(r.windows_ms):
            use = (end + 145 < t) & (known < t)
            self.assertEqual(r.eligible[i], use.sum())
            if not use.any():
                self.assertEqual(r.weights[i], 0)
                continue
            x = (b - a)[use, None]
            w = np.linalg.lstsq(x, (y - a)[use], rcond=None)[0][0]
            self.assertAlmostEqual(r.weights[i], np.clip(w, 0, 1))
            self.assertEqual(
                r.picks[i], ((y - b)[use] ** 2).sum() < ((y - a)[use] ** 2).sum()
            )

    def test_invalid_times_and_values(self):
        for kw in [
            dict(gap_ms=-1),
            dict(reported_ms=[0, 7, 16, 29, 39]),
            dict(window_ms=[0, 0, 0, 10, 30]),
            dict(end_ms=[1.0] * 5),
            dict(gap_ms=True),
        ]:
            with self.assertRaises(ValueError):
                self.run_pair([0] * 5, **kw)
        with self.assertRaises(ValueError):
            self.run_pair([np.nan] * 5)
