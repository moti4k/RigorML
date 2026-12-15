"""Recompute continuation eligibility and counts without accessing any test files."""

from copy import deepcopy
import json
from statistics import fmean
import unittest
from unittest.mock import patch

from benchmarks.system.auto.horizon.cost import curves, grade, replay
from ml_system.auto import seal


class FeedbackCost(unittest.TestCase):
    def setUp(self):
        folder = curves.HERE
        self.plan = seal.load(
            folder / "decisions.json", (folder / "decisions.sha256").read_text().strip()
        )
        self.data = seal.load(folder / "curves.json", self.plan["curves"])
        self.report = json.loads((folder / "results.json").read_bytes())

    def test_consumption_and_transfer(self):
        costs = grade.audit(self.data, self.plan)
        self.assertEqual(self.report["costs"], costs)
        self.assertEqual(len(self.data["records"]), 30)
        rows = self.plan["rows"][15:]
        self.assertEqual(
            [sum(len(p[k]["paid"]) for p in rows) for k in ("archive", "rank", "sunk")],
            [25, 78, 28],
        )
        panel = self.report["tasks"][5:]
        for k, expected in [
            ("archive", 0.281971),
            ("rank", 0.280942),
            ("sunk", 0.284611),
        ]:
            self.assertAlmostEqual(
                fmean(fmean(v[k] for v in task["folds"]) for task in panel),
                expected,
                places=6,
            )

    def test_refuse_mutated_charges_and_orders(self):
        for key in ["savings", "common", "cap", "order", "charge"]:
            p = deepcopy(self.plan)
            last = p["rows"][-1]
            if key == "savings":
                p[key] += 1
            elif key == "order":
                last["rank"]["order"].reverse()
            elif key == "charge":
                last["rank"]["charge"] += 1
            else:
                last[key] += 1
            with self.assertRaises(ValueError):
                grade.audit(self.data, p)

    def test_unreached_scores_cannot_affect_decisions(self):
        r = self.data["records"][15]
        ordered = replay.rank(replay.prefix(r))
        budget = r["ns"][ordered[0]][2] - 1
        a = replay.purchase(r, ordered, budget)
        self.assertEqual(a["paid"], [])
        self.assertEqual(a["charge"], budget)
        for k in ordered:
            r["scores"][k][2] = 0
        self.assertEqual(a, replay.purchase(r, ordered, budget))
        self.assertEqual(replay.purchase(r, ordered, budget + 1)["paid"], [ordered[0]])

    def test_rebuild_order_without_test_labels(self):
        # Replay the measured clock so that host load cannot change affordability.
        times = []
        for p in self.plan["rows"]:
            times.extend(
                [0, p["rank_ns"], p["rank_ns"], p["rank_ns"] + p["archive_ns"]]
            )
        with patch.object(replay, "now", side_effect=times):
            fresh = replay.replay(self.data)
        self.assertEqual(fresh["rows"], self.plan["rows"])
        self.assertEqual(fresh["savings"], self.plan["savings"])
