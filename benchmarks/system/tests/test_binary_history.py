"""Settlement markers can be dated before market close and must never be signals."""

import copy
import unittest

from benchmarks.system.auto.binary import evaluate as ev
from ml_system.trading_history import prices, midpoint


def point(t, price, width=300):
    return dict(timestamp=t, price=price, resolution_seconds=width)


def page(*data):
    return dict(
        data=list(data), pagination=dict(has_more=False, next_cursor=None, offset=0)
    )


def candle(t, bid, ask):
    return dict(
        end_period_ts=t,
        yes_bid=dict(close_dollars=bid),
        yes_ask=dict(close_dollars=ask),
    )


class Histories(unittest.TestCase):
    def read(self, h):
        return prices(h, start=0, cutoff=630, width=300)

    def test_payout_at_or_before_cutoff(self):
        for terminal in (0, 1, 0.5):
            for t in (0, 300, 600, 630, 900):
                h = page(point(300, 0.49), point(t, terminal, 0), point(600, 0.99))
                self.assertEqual(self.read(h), [point(300, 0.49)])
        self.assertEqual(self.read(page(point(300, 0.5, 0))), [])
        self.assertEqual(
            self.read(page(point(330, 0.8), point(331, 0.9))), [point(330, 0.8)]
        )

    def test_rejects_ambiguous_prices_and_pages(self):
        for h in (
            page(point(300, 0.7), point(300, 0.7)),
            page(point(300, 0.3, 60)),
            page(point(300, 0.7, -1)),
            page(point(300, True)),
            page(point(0, "nan")),
            page(point(0, 1.3)),
            page(point(0, 0.3, False)),
            page(None),
            dict(data=[], pagination=None),
        ):
            with self.assertRaises(ValueError):
                self.read(h)
        for k, v in (("has_more", True), ("next_cursor", "x"), ("offset", 100)):
            h = page(point(0, 0.4))
            h["pagination"][k] = v
            with self.assertRaises(ValueError):
                self.read(h)

    def test_clock_matching(self):
        self.assertIsNone(midpoint([candle(299, 0.4, 0.6)], 300))
        for left, right in ((0.8, 0.3), ("0", ".4"), (0.7, 1), (None, 0.6)):
            self.assertIsNone(midpoint([candle(300, left, right)], 300))
        self.assertEqual(midpoint([candle(300, "0.4", ".6")], 300), 0.5)
        with self.assertRaises(ValueError):
            midpoint([candle(300, 0.4, 0.6)] * 2, 300)
        with self.assertRaises(ValueError):
            ev.indexed([dict(key="a")] * 2, lambda row: row["key"])

    def test_future_and_outcome_perturbation(self):
        first = [candle(300, 0.3, 0.5), candle(600, 0.8, 0.9), candle(900, 0.1, 0.2)]
        h = page(point(300, 0.6), point(600, 0.3), point(630, 1, 0))
        out = ev.forecasts(first, h, 0)
        first[-1] = candle(900, 0.8, 0.9)
        h["data"][1]["price"] = 0.9
        h["data"][2]["price"] = 0
        self.assertEqual(ev.forecasts(first, h, 0), out)
        self.assertEqual(out["p"], 0.6)
        self.assertEqual(out["k"], 0.4)
        self.assertEqual(
            ev.forecasts(first, page(point(300, 1, 0)), 0), "polymarket_price"
        )

    def test_resolution_schema_change_requires_agreement(self):
        k = dict(
            open_time="1970-01-01T00:00:00Z",
            close_time="1970-01-01T00:15:00Z",
            ticker="KXBTC15M-TEST",
            rules_primary="sixty seconds BRTI at least",
            status="finalized",
            result="no",
        )
        p = dict(
            eventStartTime=k["open_time"],
            endDate=k["close_time"],
            slug="btc-updown-15m-0",
            description="Bitcoin Chainlink greater than or equal TWAP",
            closed=True,
        )
        self.assertEqual(ev.metadata(k, p, 0), "unresolved")
        for field in ("umaResolutionStatus", "resolutionStatus"):
            self.assertIsNone(ev.metadata(k, dict(p, **{field: "resolved"}), 0))
        self.assertEqual(
            ev.metadata(
                k,
                dict(p, umaResolutionStatus="disputed", resolutionStatus="resolved"),
                0,
            ),
            "unresolved",
        )
        self.assertEqual(ev.metadata(k, p, 900), "window")

    def test_outcomes_are_separate_and_side_order_is_explicit(self):
        k = dict(result="no", settlement_value_dollars="0")
        p = dict(outcomes='["Down","Up"]', outcomePrices='["0","1"]')
        self.assertEqual(ev.labels(k, p), (0, 1))
        rows = [dict(k=0.1, p=0.8, ky=0, py=1)]
        self.assertAlmostEqual(ev.metrics(rows, "k")["brier"]["own"], 0.01)
        self.assertAlmostEqual(ev.metrics(rows, "p")["brier"]["own"], 0.04)
        self.assertNotEqual(
            ev.metrics(rows, "k")["gain"], ev.metrics(rows, "p")["gain"]
        )

    def test_sparse_success_does_not_pass_and_freshness_is_matched(self):
        days = {
            str(i): [dict(k=0.9, p=0.4, fresh=0.6, ky=0, py=0) for _ in range(48)]
            for i in range(8)
        }
        good = ev.review(days, "k")
        self.assertTrue(good["replication_lead"])
        sparse = copy.deepcopy(days)
        sparse["0"] = []
        sparse["1"][0]["fresh"] = None
        result = ev.review(sparse, "k")
        self.assertFalse(result["replication_lead"])
        self.assertEqual(result["common_early"]["n"], 335)
        self.assertEqual(result["common_later"]["n"], 335)
        self.assertIsNone(result["interval"])
        self.assertIsNone(result["disagreement"])


class Archive(unittest.TestCase):
    def test_summary_audits(self):
        import json
        from benchmarks.system.auto.binary.verify import HERE, verify, compare

        original = json.loads((HERE / "report.json").read_bytes())
        self.assertEqual(verify(original), 380)
        for key in ("count", "decision", "daily", "interval", "wins", "extra"):
            x = copy.deepcopy(original)
            data = x["polymarket"]
            day = ev.DATES[0]
            if key == "count":
                x["excluded"][day]["unresolved"] = 1
            elif key == "decision":
                data["replication_lead"] = True
            elif key == "daily":
                data["daily"][day]["brier"]["blend"] -= 0.001
            elif key == "interval":
                data["interval"][0] += 0.001
            elif key == "wins":
                data["days_better"] += 1
            else:
                data["daily"]["extra"] = data["daily"][day]
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(x)
        changed = copy.deepcopy(original)
        changed["kalshi"]["disagreement"]["n"] += 1
        with self.assertRaises(ValueError):
            compare(original, changed)
