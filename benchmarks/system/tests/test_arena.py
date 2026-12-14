"""Adversarial checks on separation, replay, agent isolation and score aggregation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from examples.arena.make import example
from ml_system.arena.agents import council
from ml_system.arena.bundle import forecast, replay
from ml_system.arena.decision import Bank, branches, grade, run, protect
from ml_system.arena.discovery import start
from ml_system.arena.models import evaluate
from ml_system.arena.workflow import audit, freeze, remember
from ml_system.deep_eda.design import Contract, Design
from ml_system.execution_study import available_at
from ml_system.idea_memory import ledger, summarize
from ml_system.passive import probe
from benchmarks.system.arena16.summary import summary

ROOT = Path(__file__).resolve().parents[3]
CARD = json.loads((ROOT/"examples/arena/card.json").read_text())


def regression():
    x = np.random.default_rng(16).normal(size=(360, 4))
    return pd.DataFrame(dict(a=x[:, 0], b=x[:, 1], c=x[:, 2], y=x[:, 0]*x[:, 1]+.05*x[:, 3]))


class Arena(unittest.TestCase):
    def test_mask_and_pair(self):
        frame = regression()
        saved = []
        for i in range(2):
            d = Design(frame, Contract("y", "regression", "iid"))
            estimator = Ridge(alpha=4, solver="lsqr")
            s = start(d, "table", family="abc", control=estimator)
            b = Bank(d, s, estimator)
            self.assertTrue(np.all(b.d.y[d.audit] == 0))
            self.assertTrue(np.all(b.fold.d.response[d.check] == 0))
            self.assertIsNone(b.fold.d.target)
            result, pred = run(b, trials=3)
            self.assertFalse(hasattr(estimator, "coef_"))
            self.assertEqual({t["branch"] for t in result["trials"]}, {"error", "study", "invent"})
            self.assertTrue(all(t["parent"] == "user" for t in result["trials"] if t["branch"] == "error"))
            scores = grade(d, "table", pred)
            saved.append((result["chosen"], pred["selected"], result["comparisons"], scores))
            frame.loc[d.audit, "y"] += 2000.
        self.assertEqual(saved[0][0], saved[1][0])
        np.testing.assert_array_equal(saved[0][1], saved[1][1])
        self.assertEqual(saved[0][2], saved[1][2])
        self.assertNotEqual(saved[0][3], saved[1][3])

    def test_check_blind_search(self):
        df = regression()
        d = Design(df, Contract("y", "regression", "iid"))
        base = start(d, "table", family="c")
        df.loc[d.check, "y"] *= -23
        again = start(Design(df, d.spec), "table", family="c")
        self.assertEqual(base["packet"], again["packet"])
        self.assertEqual(base["proposals_sha256"], again["proposals_sha256"])

    def test_forecast_prefix_and_query(self):
        df = regression()
        df["time"] = np.arange(len(df))
        spec = Contract("y", "regression", "time", time="time", gap=2)
        d = Design(df, spec)
        config = dict(domain="forecast", period=12)
        plan = [dict(weight=1., model="boost", operator="local")]
        q = df.drop(columns="y").iloc[:5].copy()
        with self.assertRaises(ValueError):
            forecast(d, df, config, plan, q)
        q.time += len(df)
        z = forecast(d, df, config, plan, q)
        q.loc[4, "a"] += 100
        np.testing.assert_allclose(z[:-1], forecast(d, df, config, plan, q)[:-1])
        self.assertTrue(all(d.units[fit].max()+2 < d.units[test].min() for fit, test in d.folds))

    def test_text_length_and_unseen_words(self):
        texts = ["this message contains enough tokens for testing "+str(i) for i in range(120)]
        df = pd.DataFrame({"text": texts, "label": [0, 1]*60})
        s = start(Design(df, Contract("label", "classification", "iid")), "text", family="notes")
        self.assertEqual(s["profile"]["columns"]["text"]["kind"], "text_length")
        self.assertIn("local", s["oof"])

    def test_slate_equal_weight(self):
        df = pd.DataFrame(dict(group=np.repeat(np.arange(60), [2, 4]*30), x=np.arange(180), y=[1, 0, 1, 0, 0, 0]*30))
        d = Design(df, Contract("y", "regression", "group", group="group", metric="mae"))
        np.testing.assert_allclose(evaluate(d, "ranking", d.audit, d.response[d.audit]), 0.)
        v = evaluate(d, "ranking", np.arange(6), np.array([[0, 1, 1, 0, 0, 0]]).T)
        self.assertAlmostEqual(v.mean(), (1.-1/np.log2(3))/2)
        with self.assertRaises(ValueError):
            evaluate(d, "ranking", np.arange(1), np.array([[0.]]))

    def test_incumbent_guard(self):
        d = Design(regression(), Contract("y", "regression", "iid"))
        v = d.response[d.check]
        worse = v+2.
        self.assertEqual(protect(d, "table", v, worse, screens=12)["challenger_weight"], 0.)
        self.assertEqual(protect(d, "table", worse, v, screens=12)["challenger_weight"], 1.)
        with self.assertRaises(ValueError):
            protect(d, "table", worse, v[:-1], screens=12)

    def test_deadline_and_random(self):
        d = Design(regression(), Contract("y", "regression", "iid"))
        s = start(d, "table", family="example")
        a, outputs = run(Bank(d, s), trials=3, budget=1e-10)
        self.assertTrue(a["allocation"]["over_budget"])
        self.assertEqual(a["trials"], [])
        np.testing.assert_equal(outputs["selected"], outputs["backup"])
        self.assertEqual(branches(s, "random", 1, {}), branches(s, "random", 1, {}))

    def test_sessions(self):
        s = start(Design(regression(), Contract("y", "regression", "iid")), "table", family="example")
        packet = {**s["packet"], "library": "private-study"}
        seen = []

        def engine(cases, prompt, fields, menus, **kw):
            seen.append(cases["x0"])
            return dict(x0=menus["x0"][0], x0_reason="check"), dict(seconds=1.)

        with patch("ml_system.arena.agents.codex", side_effect=engine):
            nominations, receipts = council([packet])
        self.assertEqual(len(receipts), 5)
        self.assertTrue(all("claims" not in p for p in seen[:3]))
        self.assertEqual([i for i, p in enumerate(seen) if "library" in p], [1])
        self.assertIn("risk", seen[4])
        self.assertEqual(len(branches(s, "panel", 2, nominations[0])), 3)
        nominations[0]["engineer"]["id"] = "__import__"
        with self.assertRaises(ValueError):
            branches(s, "panel", 2, nominations[0])

    def test_receipt_refit_predict_and_memory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/"run"
            csv = Path(folder)/"train.csv"
            data = example().iloc[:620]
            data.to_csv(csv, index=False)
            key = freeze(root, csv, {**CARD, "trials": 3})
            self.assertFalse((root/"audit.json").exists())
            query = example().iloc[-8:].drop(columns="defect")
            self.assertEqual(replay(root, csv, key, query).shape, (8, 2))
            with self.assertRaises(ValueError):
                replay(root, csv, key, query.assign(defect=0))
            with self.assertRaises(ValueError):
                replay(root, csv, key, data.iloc[:8].drop(columns="defect"))
            archive = Path(folder)/"memory.jsonl"
            r = remember(root, csv, key, archive)
            rows, head = ledger(archive)
            self.assertEqual(r["head"], head)
            self.assertEqual(summarize(rows[0], rows, [CARD["family"]]), {})
            self.assertTrue(all(row["panel"] == "paired-development" for row in rows))
            with self.assertRaises(ValueError):
                remember(root, csv, key, archive)
            self.assertEqual(audit(root, csv, key), audit(root, csv, key))
            with self.assertRaises(ValueError):
                replay(root, csv, "0"*64)
            with (root/"forecasts.npz").open("ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                audit(root, csv, key)

    def test_host_down_keeps_fallback(self):
        with tempfile.TemporaryDirectory() as f:
            p = Path(f)/"x.csv"
            example().iloc[:320].to_csv(p, index=False)
            dest = Path(f)/"run"
            with patch("ml_system.arena.workflow.council", side_effect=TimeoutError("timeout")):
                key = freeze(dest, p, CARD, policy="panel")
            result = audit(dest, p, key)
            self.assertIn("TimeoutError", result["fallback_reason"])
            self.assertEqual(result["policy"], "strong")

    def test_feed_clocks(self):
        v = available_at([10, 11, 12, 16, 20], [6, 8, 12], [15, 10, 18], [1, 2, 3], latency_ms=3, stale_ms=7)
        np.testing.assert_allclose(v, [np.nan, np.nan, 2, np.nan, np.nan], equal_nan=True)
        with self.assertRaises(ValueError):
            available_at([1], [], [], [], latency_ms=-1, stale_ms=1)

    def test_queue(self):
        quotes = [(t, .5, .52, 4., 7., True) for t in range(30000, 35000, 100)]
        prints = [(30500, 30500, .5, 3.)]
        self.assertEqual(probe(quotes, prints, 0, queue_factor=.5)[0]["depleted"], 1)
        self.assertEqual(probe(quotes, prints, 0)[0]["depleted"], 0)
        with self.assertRaises(ValueError):
            probe(quotes, prints, 0, horizon_ms=-10)

    def test_transfer_waveform_is_fold_local(self):
        from ml_system.arena.models import Fold, Recipe
        x = np.random.default_rng(16).normal(size=(140, 32))
        df = pd.DataFrame(x, columns=[f"v{i:03}" for i in range(32)])
        df["y"] = (x[:, 0] > 0).astype(int)
        d = Design(df, Contract("y", "classification", "iid"))
        pred = Fold(d, d.search, d.check, "waveform", 12).predict(Recipe("specialist"))
        df.loc[d.audit, "v001"] = 1.e8
        other = Design(df, d.spec)
        np.testing.assert_allclose(pred, Fold(other, other.search, other.check, "waveform", 12).predict(
            Recipe("specialist")))
        candidates = start(d, "waveform", family="waves", specialist=True)
        result, z = run(Bank(d, candidates), trials=4)
        self.assertEqual(result["trials"][-1]["id"], "transfer-specialist")
        np.testing.assert_allclose(pred, z["transfer-specialist"][:len(d.check)])

    def test_transfer_size_limit(self):
        d = Design(regression(), Contract("y", "regression", "iid"))
        with self.assertRaises(ValueError):
            start(d, "waveform", family="waves", specialist=True)

    def test_followup(self):
        from benchmarks.system.arena16.followup import additional, transfer
        self.assertEqual(additional()["comparisons"]["panel/codex"]["losses"], 4)
        self.assertEqual(transfer()["comparisons"]["guarded/original"]["wins"], 6)

    def test_archive(self):
        p = summary("confirm")
        self.assertEqual((p["tasks"], p["splits"]), (30, 57))
        self.assertEqual(p["comparisons"]["arena/strong"]["wins"], 6)
        self.assertEqual(p["comparisons"]["arena/eda15"]["losses"], 4)
        self.assertEqual(summary("pilot")["tasks"], 12)
