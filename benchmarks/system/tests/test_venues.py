"""Public messages are observable events. A passed threshold is never an individual fill."""

import unittest
import numpy as np
from ml_system.auto import venue as v, excitation as h, arrival
from benchmarks.system.auto.venues import fit


class Clocks(unittest.TestCase):
    def test_strict_visible_and_out_of_order(self):
        e = np.array([100, 300, 200, 300, 600], dtype=np.int64)
        r = np.array([120, 310, 500, 450, 590], dtype=np.int64)
        b = v.Book(e, r, [1, 3, 2, 4, 5], [2, 4, 3, 5, 6], np.ones(5), np.ones(5))
        grid = np.array([120, 121, 310, 311, 450, 451, 501, 600, 601])
        ids, valid = b.at(grid)
        self.assertFalse(valid[0])
        self.assertEqual(list(b.bid[ids[valid]]), [1, 1, 3, 3, 4, 4, 4, 5])
        self.assertEqual(b.at(np.array([300]), False)[0][0], 3)

    def test_activity_unit_and_lag(self):
        e = np.array([0, 5, 5, 99999, 100000, 240000, 450000], dtype=np.int64)
        r = np.array(
            [0, 111000, 111000, 111000, 180000, 280000, 490000], dtype=np.int64
        )
        units = arrival.group(e, r, 0)
        self.assertEqual(list(units["arrival"][:5]), [1, 2, 1, 0, 1])
        self.assertEqual(list(units["visible"][:5]), [1, 3, 1, 0, 1])
        self.assertEqual(list(units["event"][:5]), [3, 1, 1, 0, 1])
        self.assertEqual(list(units["floor"][:6]), [1, 3, 1, 0, 0, 1])
        a = h.kernels([1, 0, 0, 0])
        b = h.kernels([1, 0, 0, 100])
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a[0], [0, 0])
        np.testing.assert_allclose(a[1], 1 - np.exp(-0.1 / np.array([0.2, 5.0])))
        np.testing.assert_allclose(h.kernels(np.r_[1, np.zeros(3000)]).sum(0), [1, 1])

    def test_delayed_updates(self):
        x = np.ones((fit.N, 1))
        y = np.zeros(fit.N)
        y[0] = 100.0
        ready = fit.GRID + 2 * v.SECOND
        ready[0] = 3600 * v.SECOND
        model = fit.train(x[:8], np.zeros(8), False)
        z = fit.rolling(x, model, y, ready, np.ones(len(y), bool))
        self.assertTrue((z[:1440] == 0).all())
        self.assertGreater(z[1440], 0)

    def test_offline_shuffle(self):
        ix = fit.PERM[::50] // 50
        self.assertTrue((ix != np.arange(fit.N)).all())
        np.testing.assert_array_equal(ix // 720, np.arange(fit.N) // 720)
        np.testing.assert_array_equal(np.sort(ix), np.arange(fit.N))

    def test_pressure_not_future(self):
        e = np.array([100, 101, 102, 103], dtype=np.int64)
        r = e.copy()
        r[0] = 500
        a = v.Tape(e, r, [1] * 4, [1.0, 2.0, 3.0, 4.0], [-1, 1, -1, 1])
        np.testing.assert_allclose(
            a.pressure(np.array([101, 102, 103, 104, 500, 501])),
            [0, 1, -0.2, 1 / 3, 1 / 3, 0.2],
        )

    def test_subcritical_fit(self):
        y = np.random.default_rng(42).poisson(1.5, size=700)
        x = h.kernels(y)
        weights = h.fit(x, y)
        self.assertTrue(min(weights) >= 0 and sum(weights[1:]) <= 0.995001)
        self.assertTrue(np.all(h.predict(weights, x) > 0))


class Passive(unittest.TestCase):
    def example(self, change=None, side=-1, silence=False):
        tick = np.arange(0, 7_000_000, 100_000, dtype=np.int64)
        if silence:
            tick = tick[tick < 1_500_000]
        px = np.where(tick >= (change or 9_000_000), 99.0, 100.0)
        qty = np.ones(len(px)) * 0.002
        b = v.Book(tick, tick, px, px + 1, qty, qty)
        e = np.array(
            [1, 1_350_000, 1_400_000, 1_500_000, 1_600_000, 6_500_000], dtype=np.int64
        )
        tape = v.Tape(e, e, [100] * 6, [1, 0.01, 0.001, 0.001, 0.001, 1], [side] * 6)
        return v.passive(b, tape, np.array([1_000_000]), 1, 250_000)

    def test_guard_and_tied_touch(self):
        first = self.example()
        self.assertEqual(first["y"][0], 1)
        self.assertEqual(first["time"][0], 350_000)
        tied = self.example(1_600_000)
        self.assertEqual(tied["status"][0], 2)
        self.assertEqual(tied["y"][0], 0)
        self.assertEqual(tied["alone"][0], 1)
        changed = self.example(1_100_000)
        self.assertEqual(changed["time"][0], 0)
        self.assertEqual(changed["status"][0], 2)

    def test_missing_and_direction(self):
        self.assertTrue(np.isnan(self.example(silence=True)["y"][0]))
        wrong = self.example(side=1)
        self.assertEqual(wrong["alone"][0], 0.0)
        self.assertEqual(wrong["status"][0], 0)

    def test_risk_mass_censoring_and_ties(self):
        result = v.competing([0, 2, 2, 2, 3], [2, 1, 2, 0, 1], [0, 2, 3])
        self.assertAlmostEqual(result[0]["changed"], 0.2)
        self.assertAlmostEqual(result[1]["alive"], 0.4)
        self.assertAlmostEqual(result[-1]["clear"], 0.6)
        self.assertAlmostEqual(result[-1]["changed"], 0.4)
        self.assertIsNone(v.competing([1], [0], [2])[0]["alive"])
        self.assertIsNone(v.competing([0], [-1], [0])[0]["changed"])


class FollowUp(unittest.TestCase):
    def test_decompose_no_leakage(self):
        from ml_system.auto.intensity_review import decompose

        e = decompose([2, 4, 0, 1], [1, 1, 1, 1], [2, 2, 2, 2], [0, 0, 1, 1])
        self.assertAlmostEqual(e["full"], e["rate"])
        self.assertAlmostEqual(e["timing"], 0)
        # Second-hour forecasts both rescale to three using only the preceding hour.
        self.assertAlmostEqual(e["adjusted_vs_adjusted_local"], (6 * np.log(2) - 2) / 4)
        f = decompose([2, 1], [1, 2], [2, 1], [0, 0])
        self.assertAlmostEqual(f["rate"], 0)
        self.assertAlmostEqual(f["timing"], np.log(2) / 2)

    def test_provenance(self):
        from benchmarks.system.auto.venues.verify import check, HERE

        self.assertEqual(
            check(HERE),
            dict(
                panels=8,
                bins=6902400,
                prices=88036,
                active=7,
                orders=194728,
                december_bybit_timing_losses=4,
            ),
        )

    def test_incomplete_stream(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "day.csv"
            p.write_text("timestamp,local_timestamp\n101,102\n301,302\n")
            with self.assertRaisesRegex(ValueError, "first and last"):
                arrival.load(p, 0)


if __name__ == "__main__":
    unittest.main()
