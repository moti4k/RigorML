"""Audit existing individual development responses without calling an agent."""

import unittest
from unittest.mock import patch

from benchmarks.system.auto.reasoning import score
from benchmarks.system.auto.reasoning.depth import replay


class ReasoningReplay(unittest.TestCase):
    def setUp(self):
        self.design = score.read("design.json")
        self.labels = score.read("labels.json")
        self.records = score.read("receipts.json")

    def test_reconstruct_and_compare(self):
        with patch("ml_system.lab_agents.codex") as call:
            run = score.score(self.design, self.labels, self.records)
            call.assert_not_called()
        self.assertEqual(len(run["responses"]), 12)
        self.assertEqual(len(run["comparisons"]), 16)
        self.assertEqual(run["take_visible_winner"]["transfer_best"], 5)
        for pair in run["comparisons"]:
            if pair["comparable"]:
                self.assertEqual(pair["better"] + pair["worse"] + pair["tied"], 8)
            else:
                self.assertNotIn("mean_change_pp", pair)

    def test_wrong_prompt_and_wrong_transfer_labels(self):
        self.records[0]["prompt_sha"] = "invalid"
        with self.assertRaisesRegex(ValueError, "provenance"):
            score.score(self.design, self.labels, self.records)
        self.labels["case1"]["loss"][0] += 1
        with self.assertRaisesRegex(ValueError, "transfer"):
            score.validate(self.design, self.labels)

    def test_same_later_period_within_each_series(self):
        trials = replay()
        self.assertEqual(len(trials), 3)
        for metric in trials.values():
            self.assertEqual([x["blocks"] for x in metric["picks"]], [8, 16, 32])
            self.assertEqual(metric["common_tail"]["blocks"], 32)
        self.assertEqual(trials["case3"]["stable_misses"], [8])
