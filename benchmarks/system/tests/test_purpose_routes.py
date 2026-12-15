"""Verify solver handoffs and a real example without any optional AutoML dependencies."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from examples.research import combine
from ml_system.auto import brief, open_search, routes, stacking, tracker


class PurposeRoutes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "example.csv"
        i = np.arange(600)
        pd.DataFrame(dict(x=i, y=i % 3, batch=i // 5, time=i)).to_csv(self.data, index=False)

    def test_native_override_and_boundaries(self):
        for domain, score in (
            ("general", "custom F1"),
            ("vision", "Dice"),
            ("market", "log_loss"),
            ("series", "ndcg10"),
        ):
            job = brief.start(
                "Original objective",
                "missing",
                domain,
                "blind",
                purpose="competition",
                metric=score,
            )
            self.assertEqual([x["path"] for x in job["routes"]], ["native"])
            self.assertFalse(any(c["queries"] for c in job["channels"].values()))
            self.assertNotIn("catalogues", job["next"])
            self.assertTrue(job["questions"])
        job = brief.start("Keep my trainer", "ready", "general", "open", native=True, metric="rmse")
        self.assertEqual(job["decision"]["path"], "native")
        self.assertTrue(all(c["queries"] for c in job["channels"].values()))
        with self.assertRaises(ValueError):
            brief.start("x", "ready", "text", "open", metric="\n")

    def test_purpose_persists_after_restart(self):
        for purpose, word in (
            ("competition", "leaderboard"),
            ("research", "ablation"),
            ("production", "incumbent"),
        ):
            job = brief.start(
                "Predict demand", "ready", "series", "offline", purpose=purpose, metric="rmse"
            )
            folder = self.root / purpose
            initial = brief.scaffold(job, folder, 30)
            rows, head, _ = tracker.read(folder, initial["receipt"])
            self.assertIn("rmse", initial["handoff"]["test"])
            self.assertIn("seasonal", rows["mechanism"]["action"])
            self.assertIn(word, rows["audit"]["action"])
            self.assertEqual(head, initial["receipt"])
            self.assertEqual(initial["remaining_minutes"], 30)
            self.assertIn("local", rows["sources"]["action"])

    def test_supported_hints_reach_actual_evaluator(self):
        for metric in routes.METRICS:
            domain = {"ndcg10": "retrieval", "mae": "series"}.get(metric, "general")
            job = brief.start("Predict", "ready", domain, "offline", metric=metric)
            self.assertEqual(job["routes"][0]["path"], "auto open")
            fields = job["decision"]["card_fields"]
            spec = fields["contract"]
            spec.update(target="y")
            spec.setdefault("split", "iid")
            if spec["split"] == "time":
                spec.update(time="time")
            if spec["split"] == "group":
                spec.update(group="batch")
            card = dict(
                **fields,
                goal="Test",
                unit="one",
                known_at="earlier",
                data_origin="fixture",
                failure_cost="errors",
                seconds=10,
                trials=3,
                family="test",
            )
            d = open_search.design(self.data, card)
            self.assertGreater(len(d.audit), 0)
            self.assertEqual(d.spec.split, spec["split"])

    def test_example_withheld_labels_and_integrity(self):
        card = json.loads(Path(combine.__file__).with_name("digits.json").read_bytes())
        card["contract"]["target"] = "y"
        root = self.root / "run"
        ticket = combine.freeze(self.data, card, root)
        report = combine.audit(self.data, root, ticket)
        self.assertEqual(report["rule"], "stack")
        self.assertTrue(np.isfinite(report["score"]))
        self.assertNotIn("y", pd.read_csv(root / "exchange" / "query.csv"))
        with self.assertRaises(ValueError):
            combine.audit(self.data, root, "x")
        d = open_search.design(self.data, card)
        a, b = stacking.partition(d)

        class Stop(Exception):
            pass

        def solver(exchange, seed, tune, seconds):
            idx, y = tune
            np.testing.assert_array_equal(idx, a)
            np.testing.assert_array_equal(y, d.y[d.check[a]])
            self.assertFalse(set(idx) & set(b))
            self.assertNotIn("y", pd.read_csv(exchange / "query.csv"))
            raise Stop

        with patch.object(combine, "train", solver), self.assertRaises(Stop):
            combine.freeze(self.data, card, self.root / "tuned", 1)
