from pathlib import Path
import json
import unittest

import numpy as np
import pandas as pd

from ml_system import behavior, microstudy, trading


class MarketDiagnosticsTest(unittest.TestCase):
    def test_receipt_and_spread(self):
        # One decision at t=5. The quote at 5.2 cannot enter at 5.1.
        df = pd.DataFrame(dict(seconds=[0., 4., 5., 5.2, 6.05],
                               bid=[99, 99, 99, 139, 100], ask=[101, 101, 101, 141, 102],
                               bid_size=[3, 3, 6, 1, 1], ask_size=[1, 1, 1, 8, 8]))
        kwargs = dict(start=5., end=8., max_age=2.)
        r = microstudy.study(df, **kwargs)
        self.assertEqual(r["evaluated"], 1)
        self.assertEqual(r["results"]["queue"]["signed_mid_bps"], 100)
        self.assertEqual(r["results"]["queue"]["cross_bps"], -100)
        self.assertLess(microstudy.study(df, fee_bps=1, **kwargs)["results"]["queue"]["after_fee_bps"], -100)
        df.loc[3, "ask"] = 0.
        self.assertEqual(microstudy.study(df, **kwargs)["unmeasured"], 1)
        with self.assertRaises(ValueError):
            microstudy.study(df.iloc[::-1], **kwargs)

    def test_ties_and_staleness(self):
        df = pd.DataFrame(dict(seconds=[0, 4, 5, 5, 6], bid=[99, 99, 99, 99, 100],
                               ask=[101, 101, 101, 101, 102], bid_size=[1, 1, 9, 1, 1], ask_size=2))
        r = microstudy.study(df, start=5., end=9.)
        self.assertEqual(r["results"]["queue"]["signed_mid_bps"], -100)
        r = microstudy.study(df.iloc[:-1], start=5., end=9., max_age=.2)
        self.assertIsNone(r["results"]["queue"]["cross_bps"])

    def test_sample(self):
        data = json.loads((Path(__file__).parents[1] / "quotes-c111.json").read_text())
        self.assertEqual(sum(r["events"] for r in data.values()), 1041889)
        self.assertEqual(sum(r["scenarios"][0]["evaluated"] for r in data.values()), 12876)
        for row in data.values():
            for s in row["scenarios"]:
                self.assertEqual(s["unmeasured"]+s["evaluated"], s["eligible"])
                for key in ["queue", "flow"]:
                    self.assertLess(s["results"][key]["cross_bps"], 0)

    def test_complete_panels(self):
        rng = np.random.default_rng(108)
        x = rng.normal(size=1600)
        t = np.arange(len(x))
        df = pd.DataFrame(dict(session=t//40, decision=t, available=t-1, observed=t+2, state=t%2,
                               action=(x>.5).astype(int)-(x<-.5).astype(int),
                               spread=rng.normal(size=len(x)), balance=x))
        def fit(data, complete=True):
            return behavior.evaluate(data, ["spread"], ["balance"], complete=complete)
        r = fit(df)
        self.assertEqual((r["purged"], r["held"], r["matched"]), (2, 400, 400))
        self.assertTrue(r["cleared_controls"])
        self.assertFalse(fit(df.assign(balance=df.spread))["cleared_controls"])
        for bad in (df[df.action != 0], df.assign(available=t+1), df.assign(state=t)):
            with self.assertRaises(ValueError):
                fit(bad)
        with self.assertRaises(ValueError):
            fit(df, False)

    def test_route_model(self):
        self.assertEqual(trading.market_tracks("модель HFT для стакана"), ["hft"])
        self.assertEqual(trading.market_tracks("модель спроса на товары"), [])
        self.assertEqual(trading.market_tracks("LLM прогноз на крипте"), ["llm", "spot"])
