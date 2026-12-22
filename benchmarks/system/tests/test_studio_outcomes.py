"""Model quality, decision boundaries and schedule coverage are distinct claims."""

import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import json

from ml_system.studio import coverage, outcomes


class ScheduledCoverage(unittest.TestCase):
    def counts(self, slots, forecasts, paired, expired=0):
        return coverage.calculate(
            dict(planned=100, slots=slots, forecasts=forecasts, paired=paired, expired=expired),
            100,
            "0.95",
        )

    def test_partial_coverage_and_disjoint_states(self):
        for due in range(0, 101, 5):
            for delivered in range(0, due + 1):
                for observed in {0, delivered // 2, delivered}:
                    c = self.counts(due, delivered, observed)
                    self.assertEqual(
                        sum(c[k] for k in ("paired", "pending", "expired", "future", "missed")), 100
                    )
                    self.assertEqual(c["ceiling"], 100 - (due - delivered))
                    self.assertEqual(c["slack"], 5 - (due - delivered))
                    self.assertEqual(c["state"] == "impossible", c["ceiling"] < 95)
                    self.assertEqual(c["state"] == "met", observed >= 95)

    def test_boundaries_and_settlement_reads(self):
        self.assertEqual(self.counts(0, 0, 0)["state"], "open")
        self.assertEqual(self.counts(20, 19, 17)["state"], "open")
        self.assertEqual(self.counts(20, 18, 16)["state"], "at_risk")
        self.assertEqual(self.counts(100, 96, 92, 1)["state"], "awaiting")
        self.assertEqual(self.counts(102, 96, 92, 2)["state"], "impossible")
        self.assertEqual(self.counts(102, 96, 95, 1)["state"], "met")
        self.assertEqual(self.counts(80, 78, 75, 1)["min_future"], 18)

    def test_exact_decimal_threshold(self):
        for n, m, expected in [(100, ".07", 7), (2016, "0.95", 1916), (4, "1", 4)]:
            x = coverage.calculate(dict(planned=n, slots=0, forecasts=0, paired=0), n, m)
            self.assertEqual(x["required"], expected)
        for m in ["0", "0.0", "95", "1.01", "-0.1", "1e-10", "NaN", "0.123456789"]:
            with self.assertRaises(ValueError):
                coverage.fraction(m)

    def test_reject_inconsistent_counts(self):
        for change in (
            dict(planned=99),
            dict(forecasts=6),
            dict(paired=5),
            dict(expired=2),
            dict(unresolved=2),
            dict(missed={"x": 2}),
            dict(slots=True),
            dict(paired=-1),
            dict(forecasts=4.0),
        ):
            base = dict(planned=100, slots=5, forecasts=4, paired=3)
            with self.assertRaises(ValueError):
                coverage.calculate({**base, **change}, 100, "0.95")

    def test_refresh_and_redaction(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "private.json"
            spec = dict(file=str(f), planned=10, minimum="0.8", stale_minutes=1, label="safe")
            at = 1700000000000
            info = dict(planned=10, slots=4, forecasts=3, paired=2, missed={"secret": 1})
            f.write_text(json.dumps(dict(at=at, summary=info, raw="never include")))
            out = coverage.read(spec, at)
            for x in ["secret", "private.json", "never include"]:
                self.assertNotIn(x, json.dumps(out))
            self.assertFalse(out["stale"])
            self.assertTrue(coverage.read(spec, at + 60001)["stale"])
            with self.assertRaises(ValueError):
                coverage.read(spec, at - 30000)
            for content in ["{}", "{", '{"summary":null}', "x" * 65537]:
                f.write_text(content)
                self.assertEqual(coverage.snapshot(spec), {"error": True})


class StudyOutcomes(unittest.TestCase):
    def outcome(self, metric, value, bounds, **changes):
        sample = dict(
            domain="image",
            metric=metric,
            score=value,
            baseline=0.5,
            reference="a",
            candidates={"control": dict(name="b")},
            pick="control",
            interval=bounds,
        )
        return outcomes.summarize({**sample, **changes})

    def test_contrasts(self):
        for metric in ("rmse", "log_loss", "mae", "brier"):
            self.assertEqual(self.outcome(metric, 0.25, [0.1, 0.4])["gain"], 0.25)
            self.assertEqual(self.outcome(metric, 0.25, [0.1, 0.4])["verdict"], "positive")
        for metric in ("accuracy", "ndcg10"):
            self.assertEqual(self.outcome(metric, 0.25, [-0.4, -0.1])["gain"], -0.25)
            self.assertEqual(self.outcome(metric, 0.25, [-0.4, -0.1])["verdict"], "negative")
        self.assertEqual(self.outcome("mae", 0.25, [])["verdict"], "no_interval")
        self.assertEqual(self.outcome("mae", 0.25, [0, 0.4])["verdict"], "uncertain")
        self.assertEqual(self.outcome("mae", 0.5, [0, 0])["verdict"], "tie")
        self.assertEqual(self.outcome("mae", 0.5, [0, 0], unchanged=True)["verdict"], "unchanged")
        with self.assertRaises(ValueError):
            self.outcome("mae", 0.3, [], unchanged=True)
        with self.assertRaises(ValueError):
            self.outcome("unspecified", 0.3, [])

    def test_invalid_bounds(self):
        for bounds in ([1], [1, 0], [0, float("nan")], [0, True], "01"):
            with self.assertRaises(ValueError):
                outcomes.interval(dict(ci95=bounds))
        self.assertEqual(outcomes.interval({"ci95": None}), [])

    def test_market_no_live_claim(self):
        def market(key="rule", matched=100, **kwargs):
            stress = dict(
                actions=5, unresolved=0, net_bps=0.3, late_net_bps=0.2, stress_fee_bps=0.1
            )
            picked = dict(name=key, rules=[dict(id=key, audit={**stress, **kwargs})])
            return self.outcome(
                "net_bps",
                0.3,
                [],
                domain="market",
                scheduled=100,
                matched=matched,
                baseline=0,
                candidates={"control": picked},
            )["verdict"]

        self.assertEqual(market("flat"), "no_trade")
        self.assertEqual(market(matched=95), "incomplete")
        self.assertEqual(market(unresolved=1), "incomplete")
        self.assertEqual(market(stress_fee_bps=-0.01), "fragile")
        self.assertEqual(market(late_net_bps=0), "fragile")
        self.assertEqual(market(), "simulation_only")

    def test_unfinished_and_untrusted(self):
        view = dict(request="a" * 64, status="running", next="search", score=0.2, baseline=0.4)
        with patch("ml_system.studio.study.snapshot", return_value=view):
            self.assertEqual(
                outcomes.result(None), {k: view[k] for k in ("request", "status", "next")}
            )
            with self.assertRaises(ValueError):
                outcomes.result(None, "b" * 64)
        with patch("ml_system.studio.study.snapshot", return_value={"error": True}):
            with self.assertRaises(ValueError):
                outcomes.result(None)
