"""Revisions, matching, primary attribution and contamination controls."""

import sqlite3
import unittest

from benchmarks.campaign import refresh_solutions as build
from ml_system.campaign import effects, solutions


class RefreshTest(unittest.TestCase):
    def test_scanner(self):
        rules = build.patterns((build.ROOT / "methods.tsv").read_text())
        self.assertEqual(
            build.locate(
                "exploration sagittal https://example.com/tta file_foo_gru", rules
            ),
            {},
        )
        hit = build.locate("Try GRU\nA GRU failed.\nUse LoRA", rules)
        self.assertEqual(hit["gru"], [2, build.digest("A GRU failed."), True])
        self.assertFalse(hit["lora"][2])

    def test_pins(self):
        old, _, stats = solutions.read_catalog(historical=True)
        self.assertEqual((stats["materials"], stats["mentions"]), (3318, 6167))
        live, _, counts = solutions.catalog()
        self.assertEqual(counts["topics"], 2661)
        self.assertEqual(counts["mentions"], 6801)
        urls = {r["url"] for r in old if r["kind"] == "primary"}
        posts = {r["url"]: r for r in live if r["kind"] == "primary"}
        self.assertEqual(len(set(posts) - urls), 186)
        self.assertEqual(len(urls - set(posts)), 3)
        self.assertEqual(len({r["text_hash"] for r in posts.values()}), len(posts))
        for card in effects.checked_effects(effects.RECENT):
            post = posts[card["url"]]
            self.assertEqual(
                (card["contest"], card["rank"], card["opener_sha256"]),
                (post["contest"], post["rank"], post["opener"]),
            )
        self.assertFalse(
            effects.search(
                contest="playground-series-s6e11", exclude=["playground-series-s6e11"]
            )
        )
        self.assertEqual(effects.search("focused-stacking")[0]["rank"], 10)

    def test_span_binding(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("create table writeup(contest,url,rank,body,body_kind)")
        db.execute("insert into writeup values('a','url',3,'trial  A','markdown')")
        c = dict(
            url="url",
            contest="a",
            rank=3,
            method="test",
            lines=[1, 1],
            span_sha256=build.digest("trial A"),
            opener_sha256=build.digest("trial  A"),
        )
        self.assertEqual(build.verify_contrasts(db, [c]), 1)
        for bad in (
            [c, c],
            [dict(c, rank=1)],
            [dict(c, lines=[1, 2])],
            [dict(c, span_sha256="0" * 64)],
        ):
            with self.assertRaises(ValueError):
                build.verify_contrasts(db, bad)
