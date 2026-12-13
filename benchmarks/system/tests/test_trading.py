from copy import deepcopy
from datetime import date, timedelta
from io import StringIO
import json
import unittest

from benchmarks.system import trading_panel as c91
from ml_system import trading_barriers as limits
from ml_system import trading_panel as panel
from ml_system import trading_rules as rules


def example(*bars, side="long"):
    def ts(i):
        return f"2026-01-{i:02}T00:00:00Z"
    levels = (90, 110) if side == "long" else (110, 90)
    call = dict(id="case", symbol="ASSET", side=side, entry=100, stop=levels[0], target=levels[1],
                decision="2026-01-01T22:00:00Z", available=ts(1), start=ts(2), days=len(bars), p_target=0.8)
    return dict(calls=[call], cost_bp=10, through=ts(2 + len(bars)),
                bars={"ASSET": [dict(start=ts(i + 2), open=o, high=h, low=low, close=c)
                                for i, (o, h, low, c) in enumerate(bars)]})


def resolve(*bars, **kw):
    return limits.evaluate(example(*bars, **kw))["records"]["case"]


class Limits(unittest.TestCase):
    def test_target_has_no_entry(self):
        r = resolve((105, 120, 101, 110))
        self.assertEqual((r["status"], r["net"]), ("unfilled", [0, 0]))
        self.assertAlmostEqual(r["brier"][0], 0.64)
        self.assertEqual(resolve((95, 98, 80, 90), side="short")["status"], "unfilled")

    def test_target_before_possible_entry_and_terminal_cashflow(self):
        r = resolve((104, 115, 98, 101))
        self.assertEqual([x["status"] for x in r["exits"]], ["target", "expiry"])
        self.assertAlmostEqual(r["net"][0], 0.01 - 0.001 * 2.01)
        self.assertAlmostEqual(r["net"][1], 0.1 - 0.001 * 2.1)
        self.assertEqual(r["target_bounds"], [0, 1])
        self.assertEqual(resolve((104, 115, 98, 112))["status"], "target")

    def test_side_gap_and_double_touches(self):
        self.assertEqual(resolve((100, 113, 86, 101))["target_bounds"], [0, 1])
        self.assertEqual(resolve((105, 115, 84, 95))["target_bounds"], [0, 1])
        gap = resolve((100, 101, 99, 100), (81, 115, 80, 90))
        self.assertEqual(gap["exits"][0]["price"], 81)
        self.assertAlmostEqual(gap["net"][0], -0.19 - 0.00181)
        short = resolve((100, 101, 98, 100), (120, 121, 85, 100), side="short")
        self.assertAlmostEqual(short["net"][0], -0.2 - 0.0022)
        self.assertEqual(resolve((102, 106, 85, 95), side="short")["status"], "target")

    def test_timing_unclear_but_outcome_certain(self):
        r = limits.evaluate(example((106, 115, 99, 101), (103, 113, 98, 102)))
        self.assertEqual((r["certain_targets"], r["ambiguous_outcomes"]), (1, 0))
        self.assertEqual(len(r["records"]["case"]["exits"]), 2)

    def test_censoring_is_fixed_before_outcome(self):
        ledger = example((100, 120, 100, 110))
        ledger["calls"][0]["days"] = 2
        r = limits.evaluate(ledger)
        self.assertEqual((r["mature"], r["brier"]), (0, None))
        ledger["through"] = "2026-01-04T00:00:00Z"
        with self.assertRaisesRegex(ValueError, "Missing completed"):
            limits.evaluate(ledger)

    def test_bad_inputs(self):
        for field, value in [("entry", 200), ("decision", "2026-01-02T00:00:00Z"),
                             ("available", "2026-01-01T23:00:00Z"), ("days", -1),
                             ("start", "2026-01-02T00:00"), ("p_target", float("nan"))]:
            ledger = example((103, 105, 99, 100))
            ledger["calls"][0][field] = value
            with self.assertRaises(ValueError):
                limits.evaluate(ledger)
        for ledger in [example((100, 100, 96, 101)), example((102, 104, 100, 101))]:
            ledger["bars"]["ASSET"] *= 2
            with self.assertRaises(ValueError):
                limits.evaluate(ledger)


class Ballots(unittest.TestCase):
    def test_all_prefixes_are_blind(self):
        today = date(2026, 6, 1)
        price = {today - timedelta(days=i): (100 + i, 50) for i in range(-10, 22)}
        data = dict.fromkeys(c91.SYMBOLS, price)
        before = c91.packet(data, today, "plain")[0]
        price[today + timedelta(days=1)] = 0, float("nan")
        self.assertEqual(before, c91.packet(data, today, "plain")[0])
        self.assertNotIn("2026", before)
        self.assertNotIn("USDT", before)
        self.assertEqual(c91.packet(data, today, "reverse")[0].splitlines()[1:],
                         c91.packet(data, today, "review")[0].splitlines()[:0:-1])

    def test_fees_and_opening_drawdown(self):
        report = panel.replay([[0., 0.]], [[1, 0]], 25)
        loss = 0.0025 / 1.0025
        self.assertAlmostEqual(report["compounded"], -loss)
        self.assertAlmostEqual(report["max_round_drawdown"], loss)
        self.assertAlmostEqual(report["matched_compounded"], -loss)
        self.assertEqual(panel.blocks([0.] * 7)["interval95"], [0, 0])

    def test_clock_panel_and_record_integrity(self):
        r = json.loads(c91.RECEIPT.read_bytes())
        for field, val in [("decision", "1999-01-01T00:00Z"), ("return", {}),
                           ("late_exit", "2027-01-01T00:00Z")]:
            p = deepcopy(c91.as_panel(r))
            p["rounds"][0][field] = val
            with self.assertRaises(ValueError):
                panel.evaluate(p)
        r["rounds"][1]["p"]["review"]["BTC"] = 0.3333333333
        with self.assertRaisesRegex(ValueError, "Disagreement"):
            c91.score(r)

    def test_offline_recorded_forecasts(self):
        result = c91.verify()
        self.assertEqual(result["observations"], 108)
        self.assertEqual(result["repeat"]["n"], 36)
        self.assertAlmostEqual(result["scoring"]["coin"]["brier"], 0.25)


class Portfolios(unittest.TestCase):
    def test_drift_aware_and_terminal_fees(self):
        ret, turn = rules.simulate([[1], [1]], [[1], [1]], 10)
        self.assertAlmostEqual((1 + ret[0]) * (1 + ret[1]), 0.999 / 1.001)
        self.assertAlmostEqual(turn, 1 / 1.001 + 1)
        ret, turn = rules.simulate([[0.5, 0.5]] * 2, [[2, 1], [1, 1]], 0)
        self.assertEqual(ret, [0.5, 0])
        self.assertAlmostEqual(turn, 2 + 1 / 3)
        with self.assertRaises(ValueError):
            rules.simulate([[1.1]], [[1]], 0)

    def test_dates_and_finite_prices(self):
        with self.assertRaises(ValueError):
            rules.load_csv(StringIO("date,x,x,z\n"))
        with self.assertRaisesRegex(ValueError, "Do not pad"):
            rules.check([date(2026, 1, 1), date(2026, 1, 3)], list("xyz"), [[1.] * 3] * 2, date(2026, 1, 3))

    def test_shared_blocks(self):
        r = rules.simultaneous({"x": [0.] * 91, "y": [-0.001] * 91})
        self.assertAlmostEqual(r["x"]["lower95_bp"], 0)
        self.assertAlmostEqual(r["y"]["lower95_bp"], -10)

    def test_equal_volatility_and_normalization(self):
        signals = rules.rules([[100 + i] * 5 for i in range(50)], list("abcde"))
        for values in signals.values():
            self.assertLessEqual(sum(values), 1.00000001)
            self.assertGreaterEqual(min(values), 0)
        self.assertEqual(signals["trend"], [0.2] * 5)
        self.assertAlmostEqual(signals["inverse_vol"][0], 0.2)

    def test_strategy_clock_matches_manual_shift(self):
        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(150)]
        prices = [[100 + ((i + j) % 4) + (i // 5 if i % 9 < 5 else 0) for j in range(3)]
                  for i in range(150)]
        report, _ = rules.evaluate(dates, list("xyz"), prices, dates[60])
        for lag in (1, 2):
            expected = 1.
            for i in range(60, 150):
                t = i - lag - 1
                w = [float(prices[t][j] > sum(prices[z][j] for z in range(t - 49, t + 1)) / 50) / 3
                     for j in range(3)]
                expected *= 1 + sum(weight * (prices[i][j] / prices[i-1][j] - 1) for j, weight in enumerate(w))
            self.assertAlmostEqual(report["scenarios"][f"lag{lag}_0bp"]["trend"]["compounded"], expected - 1)


class TradingRoutes(unittest.TestCase):
    def test_trading_routes_stay_selective(self):
        from ml_system.trading import market_tracks, plan
        self.assertEqual(market_tracks("AI agent SKU demand trend prediction"), [])
        self.assertEqual(market_tracks("Kalshi order book vs Polymarket"), ["binary"])
        self.assertEqual(market_tracks("Астра 6.3 на крипте"), ["llm", "spot"])
        self.assertEqual(market_tracks("HFT очередь заявок"), ["hft"])
        self.assertEqual(market_tracks("Solana memecoins crypto"), ["onchain"])
        self.assertEqual(market_tracks("crypto perpetual basis"), ["perpetual"])
        terms = plan("HFT очередь", [], ["ohlc", "book"])["checks"][0]
        self.assertIn("receipt_clock", terms["missing"])
        self.assertEqual(terms["status"], "needs_data")
        self.assertEqual(plan("spot", [], ["daily_closes"])["checks"][0]["status"], "check_inputs")

    def test_sources_and_claims(self):
        from ml_system.trading import library, search, load
        cards, _ = library()
        self.assertEqual(len([s for s in cards if s["kind"] == "example"]), 44)
        self.assertEqual(len([s for s in cards if "implementation" in s]), 13)
        self.assertEqual(search(cards, "Астра 6.3")[0]["id"], "c91")
        self.assertNotIn("claim", {c["kind"] for c in search(cards, "astra", limit=100)})
        self.assertIn("astra-social", {c["id"] for c in search(cards, "astra", kinds=["claim"])})
        self.assertEqual(search(cards, "xyzabc"), [])
        with self.assertRaises(ValueError):
            load('{"p":0.1, "p":0.99}')

    def test_verified_diagnostics(self):
        from ml_system.trading import verify
        result = verify()
        self.assertEqual(result["c92_calls"], 108)
        self.assertEqual(result["c93_passed"], [])
        self.assertFalse(result["c94_passed"])
