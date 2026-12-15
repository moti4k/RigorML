"""One clock per contract. No use of post-cutoff trades or settlement during forecasting."""

from hashlib import sha256
import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd

from benchmarks.system.auto.acquisition import clocks, markets, updates
from ml_system.auto import clock_review
from ml_system.auto.seal import encode, sha


def anchor():
    return dict(
        market_id="a",
        snapshot_id="s",
        collected_at_ms=90000,
        best_bid=0.4,
        best_ask=0.6,
        bids=[dict(price=0.4, size=2)],
        asks=[dict(price=0.6, size=1)],
    )


def edit(side, price, size, event, arrival, index):
    return dict(
        market_id="a",
        snapshot_id="s",
        side=side,
        price=price,
        size=size,
        platform_timestamp_ms=event,
        collected_at_ms=arrival,
        stored=index,
    )


class MarketClock(unittest.TestCase):
    def test_receipt_age_does_not_change_fallback_units(self):
        rows = pd.DataFrame(
            [anchor(), dict(anchor(), collected_at_ms=100001, best_bid=0.8, best_ask=0.9)]
        )
        tape = pd.DataFrame(
            [
                edit("BUY", 0.1, 100, 89999, 90000, 0),
                edit("BUY", 0.7, 100, 90000, 90001, 4),
                edit("BUY", 0.8, 1, 96000, 99000, 1),
                edit("BUY", 0.2, 100, 99999, 100001, 2),
                edit("BUY", 0.2, 100, 100001, 99999, 3),
            ]
        )
        d = markets.estimate(rows, tape, 100000)
        self.assertAlmostEqual(d["blend"], 0.65)
        self.assertAlmostEqual(d["matched"], 0.30)
        self.assertAlmostEqual(d["depth"], 1.6 / 3)
        self.assertEqual(d["age_ms"], 10000)
        old = markets.estimate(rows, tape, 200000)
        self.assertFalse(old["quoted"])
        self.assertEqual(old["mid"], 0.5)
        self.assertEqual(old["blend"], 0.5)

    def test_replacements_deletion_and_both_clocks(self):
        f = pd.DataFrame(
            [
                edit("BUY", 0.5, 2, 90003, 90004, 1),
                edit("BUY", 0.5, 9, 90002, 90003, 0),
                edit("BUY", 0.4, 0, 90004, 90004, 2),
                edit("SELL", 0.49, 1, 90005, 90007, 3),
                edit("SELL", 0.5, 1, 90007, 90005, 4),
            ]
        )
        s, n = updates.replay(pd.Series(anchor()), f, 90005)
        self.assertEqual(n, 3)
        self.assertEqual(s, {("BUY", 5000): 200, ("SELL", 6000): 100})
        self.assertEqual(updates.refresh(s), (0.55, "valid"))
        self.assertEqual(updates.refresh(updates.replay(pd.Series(anchor()), f)[0])[1], "crossed")
        self.assertEqual(updates.refresh({})[1], "empty")
        f.loc[0, "market_id"] = "another"
        with self.assertRaises(ValueError):
            updates.replay(pd.Series(anchor()), f)

    def test_clock_audit(self):
        with TemporaryDirectory() as temp:
            path, anchor = Path(temp) / "stream.csv", Path(temp) / "anchor.csv"
            t = 2**60
            pd.DataFrame(dict(s=["01", "02"], time=[t + 1, t + 3])).to_csv(anchor, index=False)
            frame = pd.DataFrame(
                dict(
                    s=["01", "01", "02", "03"],
                    event=[t, t + 3, t + 3, t + 4],
                    recv=[t + 1, t + 1, t + 3, t + 4],
                )
            )
            frame.to_csv(path, index=False)
            q = clock_review.review(
                path, "event", "recv", anchor=anchor, key="s", anchor_time="time"
            )
            self.assertEqual(q["anchor"], dict(matched=3, same_time=3))
            self.assertEqual([q[k] for k in ("earlier", "equal", "later")], [1, 2, 1])
            self.assertEqual(q["status"], "investigate")
            self.assertEqual(len(q["issues"]), 3)
            self.assertEqual(q["receipt_minus_event_p01_p50_p99"][1], 0)
            frame.to_parquet(path.with_suffix(".parquet"))
            other = clock_review.review(
                path.with_suffix(".parquet"),
                "event",
                "recv",
                anchor=anchor,
                key="s",
                anchor_time="time",
            )
            self.assertEqual(q, other)
            with self.assertRaises(ValueError):
                clock_review.review(path, "event", "recv", key="s")
            with self.assertRaises(ValueError):
                clock_review.review(path, "event", "recv", anchor=path, key="s", anchor_time="recv")

    def test_public_clock_counts(self):
        folder = markets.HERE
        c = json.loads((folder / "clocks.json").read_bytes())
        self.assertEqual(c["code"], sha(clocks.__file__))
        for kind, name in [("deltas", "delta"), ("trades", "trade")]:
            rec = json.loads((folder / (name + "-report.json")).read_bytes())
            dist = c["summary"][kind]
            for k in ("earlier", "equal", "later", "rows"):
                self.assertEqual(rec[k], dist[k])
            for x, y in zip(dist["ms"], rec["receipt_minus_event_p01_p50_p99"]):
                self.assertAlmostEqual(x, y)
            if kind == "deltas":
                self.assertEqual(rec["anchor"]["same_time"], rec["rows"])
                self.assertEqual(rec["status"], "investigate")
            else:
                self.assertEqual(rec["later"], rec["rows"])

    def test_registry(self):
        folder = markets.HERE
        a = json.loads((folder / "market-results.json").read_bytes())
        d = json.loads((folder / "updates.json").read_bytes())
        for report, keys, module, doc in [
            (a, ["source", "forecasts"], markets, "MARKETS.md"),
            (d, ["source", "predictions"], updates, "UPDATES.md"),
        ]:
            seal = sha256(encode({k: report[k] for k in keys})).hexdigest()
            self.assertEqual(seal, report["receipt"])
            self.assertEqual(report["source"]["protocol"], sha(folder / doc))
            self.assertEqual(
                report["source"].get("program", report["source"].get("code")), sha(module.__file__)
            )
        self.assertEqual(d["source"]["receipt"], sha(folder / "market-results.json"))
        for phase in ["first", "last"]:
            old, new = a[phase]["base"], d["results"][phase]
            self.assertAlmostEqual(old["brier"]["mid"], new["brier"]["original"])
            self.assertEqual(sum(new["status"].values()), 144)
            self.assertEqual(old["counts"]["quoted"], 144 - new["status"].get("missing", 0))
