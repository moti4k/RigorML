from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np

from benchmarks.system import consensus_study, metric_report
from ml_system import fold_temperature, solve
from ml_system.fit_budget import sha
from ml_system.metric_policy import challenger
from ml_system.sealed import read
from ml_system.task import Task


class PolicyTests(unittest.TestCase):
    def temperature(self, truth, sizes=(10, 10, 10)):
        y = np.array([label for k in truth for label in ([0] * k + [1] * (10-k))])
        p = np.tile([.7, .3], (len(y), 1))
        return fold_temperature.fit(Task("test", "target", "log_loss", "iid"), y, np.arange(2),
                                    [p], {"rule": {"parts": [32]}}, list(sizes))

    def test_folds_move_toward_the_nearest_optimum(self):
        for truth in ([8, 9, 8], [5, 6, 6]):
            result = self.temperature(truth)
            self.assertEqual(result["outcome"], "apply")
            self.assertGreater(min(result["candidate_gains"]), 0)
            self.assertEqual(result["rule"]["temperature"], min(result["temperatures"], key=lambda t: abs(1-t)))

    def test_no_consensus_and_bad_boundaries(self):
        result = self.temperature([6, 8, 9])
        self.assertEqual(result["rule"], {"parts": [32]})
        with self.assertRaises(ValueError):
            self.temperature([6, 8, 9], (10, 20, 1))
        with self.assertRaises(ValueError):
            solve.normalize(dict(task=dict(name="t", target="y", metric="accuracy", split="iid")), "consensus")

    def test_rule_is_bound_to_the_metric(self):
        self.assertEqual(challenger("classification", "log loss")["strategy"], "calibrated")
        self.assertEqual(challenger("regression", "rmse")["strategy"], "resampled")
        self.assertIsNone(challenger("classification", "rmse"))
        self.assertIsNone(challenger("classification", "brier"))

    def test_consensus_results_replay(self):
        spec = consensus_study.SPEC
        record = read(spec.with_name("consensus-results.json"))
        self.assertEqual(record["spec"], sha(spec))
        self.assertEqual(consensus_study.summarize(record["panels"]), record["summary"])
        corrupted = deepcopy(record["panels"])
        next(iter(corrupted.values()))["changed_decisions"] = 1
        with self.assertRaises(ValueError):
            consensus_study.summarize(corrupted)

    def test_replay_preserves_both_codex_ballots(self):
        self.assertEqual(metric_report.replay(), read(Path(metric_report.__file__).with_name("metric-c106.json")))

