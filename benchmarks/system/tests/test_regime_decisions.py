"""Decision boundaries, trajectory accounting and query independence."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from ml_system.auto import regimes
from benchmarks.system.auto.regimes import inputs, study


class Conditional(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0, 1], [0, 1], [4, 0], [4, 0]], float)
        self.y = [0, 0, 0, 0]
        self.q = np.array([[0, 1], [4, 0], [1, 1]], float)

    def test_halves_have_opposite_winners(self):
        pred, s = regimes.predict(self.p, self.y, self.q)
        self.assertEqual(s["threshold"], 2.5)
        self.assertEqual([r["best_column"] for r in s["strata"]], [0, 1])
        self.assertEqual(s["global_weights"], [0, 1])
        np.testing.assert_array_equal(pred, [0.5, 0, 1])
        for r in s["strata"]:
            self.assertAlmostEqual(sum(r["weights"]), 1)

    def test_queries_cannot_change_prior_decisions(self):
        for placebo in [False, True]:
            short, _ = regimes.predict(self.p, self.y, self.q, placebo=placebo)
            long, _ = regimes.predict(
                self.p, self.y, np.vstack((self.q, [1e6, -1e6])), placebo=placebo
            )
            np.testing.assert_array_equal(short, long[:3])
        empty_high, stats = regimes.predict(np.ones_like(self.p), self.y, self.q)
        self.assertEqual(stats["strata"][1]["development"], 0)
        np.testing.assert_allclose(empty_high, self.q @ stats["global_weights"])

    def test_query_profile_local(self):
        dev = np.tile(self.p, (10, 1))
        x = np.tile(np.array([[0], [0], [1e6], [1e6]]), (10, 1))
        self.assertTrue(
            np.isfinite(
                regimes.neighbor(dev, np.zeros(40), self.q, x, [[0], [1e6], [0]])
            ).all()
        )
        with self.assertRaises(ValueError):
            regimes.predict(self.p, self.y, [[1, np.nan]])

    def test_cli_separation_and_no_clobber(self):
        parser = ArgumentParser()
        regimes.bind(parser.add_subparsers())
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dev, query, dst = [root / f for f in ("dev", "query", "out")]
            dev.write_text("row,target,a,b\n1,0,0,1\n2,0,0,1\n3,0,4,0\n4,0,4,0\n")
            args = parser.parse_args(
                [
                    "regimes",
                    str(dev),
                    str(query),
                    str(dst),
                    "--id",
                    "row",
                    "--target",
                    "target",
                    "--models",
                    "a",
                    "b",
                ]
            )
            for bad in [
                "row,a,b\n1,0,1\n",
                "row,target,a,b\n5,0,0,1\n",
                "row,a,b\n5,0,inf\n",
            ]:
                query.write_text(bad)
                with self.assertRaises(ValueError):
                    regimes.main(args)
                self.assertFalse(dst.exists())
            query.write_text("row,b,a\n5,1,0\n")
            with redirect_stdout(StringIO()) as out:
                regimes.main(args)
            self.assertEqual(json.loads(out.getvalue())["models"], ["a", "b"])
            self.assertEqual(dst.read_text().splitlines()[1], "5,1.0,0.5")
            with self.assertRaises(FileExistsError):
                regimes.main(args)


class Study(unittest.TestCase):
    def test_no_time_travel_and_missing_clock(self):
        d = pd.DataFrame(
            dict(dteday=pd.date_range("2020-01-01", periods=90), cnt=np.arange(90))
        )
        x, y, g = inputs.history("bike", d)
        d.loc[70:, "cnt"] = -9
        altered = inputs.history("bike", d)[0]
        np.testing.assert_array_equal(x[g <= 70], altered[g <= 70])
        fit, test, folds = inputs.split("bike", g)
        self.assertLess(max(fit) + 1, min(test))
        for a, b in folds:
            self.assertLess(max(a) + 1, min(b))
        with self.assertRaises(ValueError):
            inputs.history("bike", d.drop(50))

    def test_daily_boundary_in_steel(self):
        ts = pd.date_range("2018-01-01 00:15", periods=96 * 9, freq="15min")
        dates = [
            (t - pd.Timedelta(days=1) if t.hour == t.minute == 0 else t).strftime(
                "%d/%m/%Y %H:%M"
            )
            for t in ts
        ]
        x, _, _ = inputs.history(
            "steel", pd.DataFrame({"date": dates, "Usage_kWh": np.arange(len(ts))})
        )
        self.assertEqual(len(x), 192)
        self.assertEqual(x[0, 5], 671)

    def test_pilot_cannot_see_final_rank(self):
        gains = study.picks(
            ["a", "b", "late"],
            np.array([[[1, 2, 3]], [[1, 2, 3]], [[1, 2, 3]], [[2, 1, 0]]]),
            np.zeros(1),
        )
        self.assertTrue(gains["4"]["miss"])
        self.assertEqual(gains["4"]["keep"], ["a", "b"])
        self.assertEqual(gains["4"]["chosen"], "b")
        self.assertFalse(gains["96"]["miss"])

    def test_preflight_fits(self):
        x = np.arange(32, dtype=float)[:, None]
        pred, _, _ = study.train(x, x[:, 0], np.arange(len(x)), x[0:2], False)
        self.assertEqual(pred.shape, (4, 2, 4))
