import contextlib
import io
import itertools
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from examples.research.queue_contrast import features
from ml_system.auto import scout, watch


PLAN = dict(unit="fresh day", contract="paired sign, positive favors new", arms=["a", "b"],
            margin=0, alpha=.05, scope="prospective")


def series(steps):
    return [PLAN] + [dict(step=i, id=str(i), gain={"a": x, "b": -x}) for i, x in enumerate(steps, 1)]


class WatchTests(unittest.TestCase):
    def setUp(self):
        self.start = watch.replay([PLAN])["receipt"]

    def test_exact_null(self):
        # Exhaustive fair signs, paired arms perfectly anticorrelated.
        alarms = 0
        total = 0
        for seq in itertools.product((-1, 1), repeat=9):
            result = watch.replay(series(seq), self.start)["results"]
            alarms += any(v["first_crossing"] for v in result.values())
            total += math.exp(result["a"]["log_e"])
        self.assertAlmostEqual(total, 512)
        self.assertLessEqual(alarms / 512, .05)
        self.assertGreater(alarms, 0)

    def test_restart_crossing_persists(self):
        prefix = watch.replay(series([1] * 40), self.start)
        seq = series([1] * 40 + [-1] * 80 + [0])
        replay = watch.replay(seq, prefix["receipt"])
        self.assertEqual(replay, watch.replay(seq, self.start))
        a = replay["results"]["a"]
        self.assertLess(a["log_e"], 0)
        self.assertEqual(a["ties"], 1)
        self.assertIsNotNone(a["first_crossing"])
        self.assertFalse(replay["automatic_promotion"])
        with self.assertRaises(ValueError):
            watch.replay(seq[:-1], replay["receipt"])
        seq[2]["gain"]["a"] = 0
        with self.assertRaises(ValueError):
            watch.replay(seq, prefix["receipt"])

    def test_bounds_and_family(self):
        for v in [True, float("nan"), 1.1, -2]:
            with self.assertRaises(ValueError):
                watch.replay(series([v]), self.start)
        for k, v in (("id", "1"), ("step", 8), ("gain", {"a": 1})):
            rows = series([1, 0])
            rows[2][k] = v
            with self.assertRaises(ValueError):
                watch.replay(rows, self.start)
        with self.assertRaises(ValueError):
            watch.replay(series([1]))
        with self.assertRaises(ValueError):
            watch.replay([dict(PLAN, arms=["b", "a"])], self.start)

    def test_margin_and_long_replay(self):
        logs = [0.] * len(watch.FRACTIONS)
        self.assertEqual(watch.update(logs, .1, .1), 0)
        for _ in range(5000):
            x = watch.update(logs, -1., .1)
        self.assertTrue(math.isfinite(x))
        self.assertLess(x, 0)

    def test_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "stream"
            p.write_text('{"a":1,"a":2}')
            with self.assertRaises(ValueError):
                list(watch.rows(p))


class ScoutTests(unittest.TestCase):
    def test_blind(self):
        from argparse import Namespace
        with patch.object(scout, "index", side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()) as out:
            scout.main(Namespace(profile="team", mode="blind", notes=None, also=[], minutes=None, reserve=None))
        self.assertEqual(json.loads(out.getvalue())["roles"], ["solver"])

    def test_budget(self):
        plan = scout.handoff("team", "offline", 43200, 3600)
        self.assertEqual(plan["minutes"]["search_ceiling"], 39600)
        self.assertIn("local", plan["assignments"]["source reviewer"]["input"])
        for args in [(None, 12), (100, None), (6, 6), (0, -1)]:
            with self.assertRaises(ValueError):
                scout.handoff("deep", "open", *args)

    def test_sources(self):
        r = scout.index()
        self.assertEqual(len(r), len({row["url"].lower() for row in r}))
        self.assertTrue(all(x["rank"] is None for x in r if x["kind"] == "notebook"))
        self.assertTrue(all(x["rank"] > 10 for x in r if x["kind"] == "lead"))
        self.assertEqual(len(r), 5862)

    def test_queries(self):
        result = scout.find("стакан ликвидности", limit=3)
        self.assertNotIn("book", result["expanded"])
        self.assertTrue(result["leads"])
        excluded = result["leads"][0]["contest"]
        query = scout.find("стакан ликвидности", [excluded])
        self.assertFalse(any(x["contest"] == excluded for x in query["leads"]))
        self.assertTrue(scout.find("lightgbm", kind="notebook")["leads"][0]["edges"])
        self.assertEqual(scout.find("xyzinvented")["leads"], [])

    def test_review(self):
        note = dict(url="https://example.org/p", kind="paper", locator="table 1", finding="effect",
                    limit="one split", decision="change", before="tree", after="linear", test="same groups")
        self.assertEqual(scout.review([note])["stated_changes"], [note["url"]])
        for bad in ([note, dict(note, url=note["url"]+"#sec")], [dict(note, test="")],
                    [dict(note, after="tree")], [dict(note, url="file:///tmp")]):
            with self.assertRaises(ValueError):
                scout.review(bad)

    def test_causal_and_odd(self):
        frame = pd.DataFrame([dict(offset=10, out_a=.9,
                              **{t + "_" + k: v for t in ("lag", "obs") for k, v in
                                 dict(a=.7, b=.6, bs=2, az=1, bd=4, ad=5, age=50).items()})])
        frame["lag_bs"] = 1
        e, x = features(frame)
        m = frame.copy()
        m.out_a = .1
        for t in ("lag_", "obs_"):
            m[t+"a"], m[t+"b"] = 1-frame[t+"b"], 1-frame[t+"a"]
            for a, b in (("bs", "az"), ("bd", "ad")):
                m[t+a], m[t+b] = frame[t+b], frame[t+a]
        h, y = features(m)
        np.testing.assert_allclose(e, h)
        for k in x:
            np.testing.assert_allclose(x[k], -y[k], atol=1e-14)
