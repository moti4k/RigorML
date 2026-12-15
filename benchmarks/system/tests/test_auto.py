"""Invariants for the command, the public cohort and private queue projections."""

from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from benchmarks.system.auto import panel, review
from examples.arena.make import example
from ml_system.auto import book, market, project
from ml_system.auto.seal import encode
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[3]
CARD = json.loads((ROOT / "examples/auto/market.json").read_bytes())
TABLE = json.loads((ROOT / "examples/arena/card.json").read_bytes())
C = CARD["contract"]


def fixture():
    rng = np.random.default_rng(77)
    t = np.arange(36006, dtype=np.int64)
    mid = 100 + rng.normal(0, 0.01, len(t)).cumsum()
    q = rng.uniform(1, 10, len(t))
    return pd.DataFrame(
        dict(
            session=t // 6001,
            segment=1,
            ms=t * 100,
            bid=mid - 0.005,
            ask=mid + 0.005,
            bid_size=q,
            ask_size=11 - q,
            bid_five=q + 10,
            ask_five=21 - q,
            signed_volume=rng.normal(size=len(t)),
        )
    )


class Book(unittest.TestCase):
    def test_strict_input_and_clock(self):
        for delta in [
            {"stress_ms": 5000},
            {"size": 0},
            {"min_check_actions": 0},
            {"seed": True},
            {"fee_bps": float("inf")},
        ]:
            with self.assertRaises(ValueError):
                book.check(dict(C, **delta))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.parquet"
            tick = fixture()[:24].copy()
            for bad in (
                tick.assign(ms=1),
                tick.assign(session=np.arange(24) % 2),
                tick.assign(future=0),
                tick.drop(columns="bid_five"),
            ):
                bad.to_parquet(p, index=False)
                with self.assertRaises(ValueError):
                    list(book.sessions(p))
            tick.to_parquet(p, index=False, row_group_size=6)
            self.assertEqual(len(next(book.sessions(p))), len(tick))

    def test_order_and_overlap(self):
        df = pd.DataFrame(dict(ms=np.array([5, 6, 6, 8, 7, 9, 10], dtype=np.uint64), bid=99.0, segment=1))
        clean, counts = panel.normalize(df, 10)
        self.assertEqual(clean.ms.tolist(), [5, 6, 8, 9])
        self.assertEqual(clean.bid.tolist(), [99.0, 0.0, 0.0, 99.0])
        self.assertEqual((counts["overlap"], counts["disorder"], counts["invalidated"]), (1, 2, 2))
        self.assertGreater(clean.segment.iloc[-1], clean.segment.iloc[0])

    def test_prefix_and_delayed_matching(self):
        f = fixture()[:1001].copy()
        clock = book.Clock(f, C)
        f.loc[f.ms > 10000, ["bid", "ask", "bid_size", "signed_volume"]] += 1
        future = book.Clock(f, C)
        np.testing.assert_array_equal(clock.features.iloc[0], future.features.iloc[0])
        f.loc[f.ms == 10200, "bid_size"] = 0.0001
        shock = book.Clock(f, C)
        self.assertFalse(shock.outcomes()[1][0])
        sides = np.ones((len(market.METHODS), len(shock.grid)), dtype=np.int8)
        row = market.compare(shock, sides)
        # The final scheduled decision is also censored by the recording boundary.
        self.assertEqual(row["scores"]["queue"]["unresolved"], 2)
        self.assertEqual(row["unknown_clock"], 1)
        self.assertEqual(row["insufficient_size"], 1)
        f.loc[f.ms >= 12800, "segment"] = 2
        broken = book.Clock(f, C)
        self.assertFalse(broken.outcomes()[0]["delay_ms"].clock.iloc[0])
        f.loc[f.ms >= 9500, "segment"] = 3
        self.assertNotIn(10000, book.Clock(f, C).grid)
        self.assertIn("traded", clock.features)

    def test_fees_and_clock_positions(self):
        f = fixture()[:1001].copy()
        f["bid"], f["ask"] = 99.0, 101.0
        f.loc[f.ms == 15200, ["bid", "ask"]] = [101.0, 103.0]
        f.loc[f.ms == 15700, ["bid", "ask"]] = [95.0, 97.0]
        clock = book.Clock(f, C)
        sides = np.zeros((len(market.METHODS), len(clock.grid)), dtype=np.int8)
        sides[1, 0] = 1
        sides[2, 0] = -1
        r = market.compare(clock, sides)
        n = r["matched"]
        long, short = r["scores"]["queue"], r["scores"]["opposite"]
        self.assertAlmostEqual(long["midpoint_bps"] * n, 200)
        self.assertEqual(long["gross_bps"], 0)
        self.assertAlmostEqual(short["gross_bps"] * n, -400)
        self.assertAlmostEqual(long["net_bps"] * n, -1.01)
        self.assertAlmostEqual(long["late_net_bps"] * n, -600 - 0.98)
        self.assertEqual(r["scores"]["flat"]["actions"], 0)
        self.assertIsNone(r["scores"]["flat"]["break_even_fee_bps"])

    def test_public_locks_and_threshold(self):
        r = json.loads((Path(review.__file__).parent / "results.json").read_bytes())
        self.assertEqual(sum(a["matched"] for a in review.chart()["rows"]), 116873)
        c = r["choices"]["ETHUSDT"]
        self.assertEqual(c["selected"], "flat")
        checks = deepcopy(c["checks"])
        for d in checks:
            d["scores"]["queue"]["net_bps"] = 0.005
        self.assertEqual(market.select(checks, C)["selected"], "queue")
        checks[0]["scores"]["queue"]["net_bps"] = 0.0
        self.assertEqual(market.select(checks, C)["selected"], "flat")
        c["selected"] = "tree"
        with self.assertRaises(ValueError):
            review.summarize(r)


class Route(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.root = self.home / "run"
        self.path = self.home / "quotes.parquet"
        fixture().to_parquet(self.path, index=False, row_group_size=1234)

    def test_seal_market_only_opens_check_labels(self):
        original = book.Clock.outcomes
        calls = []

        def record(clock):
            calls.append(int(clock.time[0]))
            return original(clock)

        with patch.object(book.Clock, "outcomes", record):
            ticket = project.freeze(self.root, self.path, CARD, review=False)
        self.assertEqual(calls, [i * 600100 for i in range(5)])
        self.assertFalse((self.root / "summary.json").exists())
        with self.assertRaises(FileExistsError):
            project.freeze(self.root, self.path, CARD)
        with self.assertRaises(ValueError):
            project.verify(self.root, self.path, CARD, "0" * 64)
        with self.assertRaises(ValueError):
            project.verify(self.root, self.path, dict(CARD, seconds=50), ticket)
        with patch.object(project, "leads", side_effect=AssertionError):
            summary = project.verify(self.root, self.path, CARD, ticket)
            self.assertEqual(summary, project.verify(self.root, self.path, CARD, ticket))
        self.assertEqual(summary["sources"], [])
        report = (self.root / "report.md").read_text()
        self.assertIn("Quote simulation", report)
        self.assertIn("What additional data", report)
        self.assertIn("| book | hint | verify existing |", report)
        with (self.root / "actions.npz").open("ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "actions"):
            project.verify(self.root, self.path, CARD, ticket)

    def test_conflicts_and_search(self):
        from ml_system.auto.reading import leads

        self.assertEqual(project.plan(CARD, "missing")["mode"], "offline")
        with self.assertRaises(ValueError):
            project.plan(dict(CARD, available=["timestamp"], unavailable=["timestamp"]))
        with self.assertRaises(ValueError):
            project.plan(CARD, policy="strong")
        refs = leads(
            dict(TABLE, exclude=["temperature-calibration", "https://arxiv.org/pdf/2207.08815v1"]),
            dict(selected="linear"),
        )
        self.assertTrue(any(r["kind"] == "paper" for r in refs))
        self.assertFalse(
            {"temperature-calibration", "paper:2207.08815", "wunder", "imc-prosperity-4"}
            & {r["id"] for r in refs}
        )

    def test_repeated_audit_preserves_reading_and_rejects_modified_summary(self):
        src = self.home / "data.csv"
        example().iloc[:560].to_csv(src, index=False)
        ticket = project.freeze(self.root, src, TABLE)
        with patch.object(project, "leads", return_value=[]) as finder:
            a = project.verify(self.root, src, TABLE, ticket)
            self.assertEqual(a["score"], a["audit"]["scores"]["selected"])
            project.verify(self.root, src, TABLE, ticket)
            finder.assert_called_once()
        (self.root / "summary.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "summary"):
            project.verify(self.root, src, TABLE, ticket)

    def test_archived_routes(self):
        r = json.loads(Path(review.__file__).with_name("routes.json").read_bytes())
        self.assertEqual(
            sha256(encode({x["name"]: x["receipt"] for x in r["rows"]})).hexdigest(), r["choices"]
        )
        self.assertEqual(len(r["rows"]), 7)
        self.assertEqual(sum(t["changed"] > 0 for t in r["rows"]), 1)
        self.assertEqual(sum(t["trial_count"] for t in r["rows"]), 23)

    @unittest.skipUnless(find_spec("psutil"), "Studio dependency")
    def test_studio_keeps_private_data_local(self):
        from ml_system.studio import runtime as rt

        folder = rt.dbdir(self.home / "spool")
        with self.assertRaises(ValueError):
            rt.register(
                folder, "x", rt.request(), automatic=True, library=True, csv=self.path, card=panel.CARD
            )
        key = rt.register(
            folder, "x", rt.request(), automatic=True, csv=self.path, card=panel.CARD, hourly_usd=1.5
        )
        host = dict(cpu=0, cores=4, free=100, ram=16, available=14, gpus=[])
        self.assertEqual(rt.claim(folder, host), key)
        self.assertEqual(rt.execute(folder, key), 0)
        row = rt.snapshot(folder, host)["jobs"][0]
        self.assertEqual(row["data"]["stage"], "Audited")
        self.assertEqual(len(row["data"]["project"]["rows"]), 7)
        self.assertNotIn("audit", row["data"])
        self.assertEqual(row["input_bytes"], self.path.stat().st_size)
        self.assertGreater(row["output_bytes"], 0)
        self.assertAlmostEqual(row["cost_usd"], (row["ended"] - row["started"]) * 1.5 / 3600)
        for secret in (CARD["goal"], CARD["known_at"], str(self.path), CARD["family"], "signed_volume"):
            self.assertNotIn(secret, json.dumps(row))
        (folder / key / "run/complete.json").unlink()
        self.assertNotEqual(rt.detail(folder / key)["stage"], "Audited")


@unittest.skipUnless(find_spec("psutil"), "Studio dependency")
class Limits(unittest.TestCase):
    def test_soft_limits_and_preview(self):
        from ml_system.studio import runtime as rt

        mode = rt.limits(3, 8, 2, 70)
        host = dict(cpu=0, cores=12, free=100, ram=32, available=20, gpus=[])
        self.assertFalse(rt.admit(host, [], rt.request(threads=3), mode, 2)[0])
        self.assertEqual(
            rt.admit(host, [rt.request()], rt.request(threads=3), mode, 2)[0], "CPU thread budget"
        )
        self.assertEqual(rt.admit(host, [], rt.request(ram=9), mode, 2)[0], "Available RAM")
        self.assertEqual(rt.admit(dict(host, cpu=70), [], rt.request(), mode, 2)[0], "Host CPU busy")
        with self.assertRaises(ValueError):
            rt.limits(2, 8, 9, 80)
        with tempfile.TemporaryDirectory() as tmp:
            home = rt.dbdir(Path(tmp) / "studio")
            rt.settings(home, mode=mode)
            source = home / "original.csv"
            source.write_text("a,b")
            rt.register(
                home, "job", rt.request(threads=4), csv=source, card=ROOT / "examples/arena/card.json"
            )
            self.assertIsNone(rt.claim(home, host))
            self.assertEqual(rt.snapshot(home, host)["jobs"][0]["reason"], "CPU thread budget")

    def test_core_sample(self):
        from ml_system.studio.probe import sample

        info = sample(ROOT, first=True)
        self.assertTrue(info["per_cpu"])
        self.assertTrue(all(0 <= core <= 100 for core in info["per_cpu"]))
