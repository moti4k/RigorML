import unittest

import numpy as np

from ml_system import decision, resampled
from ml_system.task import Task, score


class ResamplingTests(unittest.TestCase):
    def test_integer_masses_match_repeated_rows_for_all_metrics(self):
        labels = np.array(["A", "B"])
        actual = np.array(["B", "A", "B", "B", "A", "A"])
        p = np.array([.5, .5, .1, .6, .2, .4])
        probs = np.column_stack((1-p, p))
        counts = np.array([[1, 4, 2, 1, 3, 5], [2, 1, 4, 3, 5, 1]])
        weights = counts / counts.sum(1, keepdims=True)
        for metric in ("accuracy", "f1", "auc", "average_precision", "log_loss", "rmse", "rmsle", "log_rmse"):
            with self.subTest(metric=metric):
                task = Task("case", ["a", "b"] if "rm" in metric else "out", metric, "iid")
                y = actual if task.classification else np.column_stack((p, 1-p)) + .2
                reference = []
                for row in counts:
                    idx = np.repeat(np.arange(len(y)), row)
                    reference.append(score(task, y[idx], probs[idx], labels))
                np.testing.assert_allclose(resampled.metric_draws(task, y, labels, probs, weights),
                                           reference, rtol=1e-12)

    def test_equal_candidates_split_mass_and_preserve_groups(self):
        task = Task("case", "target", "f1", "group", group="group")
        y = np.tile([0, 0, 1], 6)
        prob = np.eye(2)[y]
        candidates = decision.rules(task.metric)
        units = np.repeat(np.arange(6), 3)
        fit = resampled.choose(task, y, np.arange(2), units, [prob]*3, candidates, seed=7)
        self.assertEqual(fit["units"], 6)
        self.assertAlmostEqual(fit["effective_options"], len(candidates))
        pred = resampled.combine(task, [prob]*3, fit["rule"])
        np.testing.assert_allclose(pred, prob)
        np.testing.assert_array_equal(y, decision.decisions(pred, fit["rule"]))

    def test_reproducibility_and_log_geometry(self):
        task = Task("case", "y", "log_rmse", "iid")
        y = np.array([1., 9.] * 7)
        candidates = [{"parts": [1, 0, 0]}, {"parts": [0, 1, 0]}]
        values = [np.ones_like(y), np.full_like(y, 9), np.full_like(y, 90)]
        args = (task, y, None, np.arange(len(y)), values, candidates)
        a = resampled.choose(*args, seed=5)
        self.assertEqual(a, resampled.choose(*args, seed=5))
        self.assertEqual(resampled.active(a["rule"]), [True, True, False])
        mixture = {"mixture": [dict(weight=.5, rule=c) for c in candidates]}
        np.testing.assert_allclose(resampled.combine(task, values, mixture), 3)
        mixture["mixture"][0]["weight"] = .9
        with self.assertRaises(ValueError):
            resampled.combine(task, values, mixture)
