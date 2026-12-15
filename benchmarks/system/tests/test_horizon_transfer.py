"""Recompute the aggregate audit, sparse follow-up and task identities offline."""

import unittest
from benchmarks.system.auto.horizon.lcbench import replay, summary, coverage, sparse
from ml_system.auto import horizon


class HistoryTransferTest(unittest.TestCase):
    def test_partition(self):
        groups = replay.menus()
        self.assertEqual(len(groups), 125)
        self.assertEqual(len(set(x for m in groups for x in m)), 2000)
        self.assertTrue(all(len(x) == 16 for x in groups))
        sample = sparse.sampled("task", 5)
        self.assertEqual(len(sample), 5)
        self.assertTrue(sample < sparse.sampled("task", 25))

    def test_prefix_only(self):
        row = dict(
            task=1,
            scores=[[0.1, 0.2, 0.3, 0.4] for _ in range(16)],
            seconds=[[2, 50] for _ in range(16)],
        )
        menu = [f"c{i:04d}" for i in range(16)]
        first = replay.pilot("a", row, menu)
        row["scores"][15][3] = 0.99
        row["seconds"][15][1] = 1e6
        self.assertEqual(first, replay.pilot("a", row, menu))
        top = replay.freeze(first, row, menu[:2])
        self.assertEqual(top["model"], menu[0])
        self.assertEqual(top["seconds"], 128)
        self.assertEqual(replay.freeze(first, row, menu[-2:])["model"], menu[-1])
        with self.assertRaises(ValueError):
            replay.freeze(first, row, [menu[1], menu[1]])
        forecast = horizon.estimate(first, dict(scope=first["scope"], races=[]))
        self.assertEqual(forecast["order"], [])

    def test_anchor_retains_leader(self):
        p = {"scores": {"a": [0.05, 0.2], "b": [0.6, 0.7], "c": [0.4, 0.5]}}
        trials = replay.choices(
            p, dict(order=["a", "c", "b"]), dict(order=["b", "a", "c"])
        )
        self.assertEqual(trials["fixed_anchor"], ["b", "a"])
        self.assertEqual(trials["anchor"], ["b", "a"])
        self.assertEqual(trials["rank"], ["b", "c"])

    def test_no_automatic_promotion(self):
        r = summary.report()
        self.assertFalse(any(r["further_replication"].values()))
        self.assertLess(r["brier"]["growing"], r["brier"]["fixed"])
        self.assertEqual(r["contrasts"]["growing_vs_fixed"]["wins"], 15)
        self.assertLess(r["contrasts"]["anchor_vs_rank"]["interval975"][0], 0)
        self.assertGreater(
            r["all_feedback_seconds"] / r["archived_seconds"]["growing"], 4
        )

    def test_identity_and_cost(self):
        report = coverage.inspect()
        paired = report["related"]["amlb-classification-all"]
        self.assertEqual((paired["task"], paired["dataset"]), (5, 34))
        self.assertEqual(report["related"]["tabarena-v0.1"]["dataset"], 0)
        self.assertLess(
            report["sparse"]["5"]["multiplier"], report["sparse"]["25"]["multiplier"]
        )
