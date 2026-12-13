from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from benchmarks.system import threshold_study
from ml_system import threshold
from ml_system.sealed import read


class ThresholdTests(unittest.TestCase):
    def test_exact_f1_search_with_ties(self):
        rng = np.random.default_rng(108)
        for _ in range(50):
            p = rng.integers(0, 7, 120) / 6
            y = rng.integers(0, 2, 120)
            expected = max(set(p), key=lambda t: (threshold.metrics(y, p >= t)["f1"], t))
            self.assertEqual(threshold.boundary(y, p), expected)
        self.assertEqual(threshold.boundary(np.array([1, 0, 1]), np.zeros(3)), 0.)

    def test_fold_boundary_and_group_integrity(self):
        y = [0, 1]*3
        p = [.1, .2, .4, .5, .8, .9]
        folds = [1, 1, 2, 2, 3, 3]
        policy = threshold.fit(y, p, folds, groups=folds)
        self.assertEqual(policy["cutoff"], .5)
        np.testing.assert_array_equal(threshold.apply(policy, [.4999, .5, .5001]), [0, 1, 1])
        with self.assertRaises(ValueError):
            threshold.fit(y, p, folds, groups=[1, 2, 1, 3, 2, 3])
        with self.assertRaises(ValueError):
            threshold.fit([0, 0] + y[2:], p, folds)
        with self.assertRaises(ValueError):
            threshold.apply(dict(policy, cutoff=.4), p)
        for values in ([np.nan], [np.inf], [-1], [1.01], [[.2, .8]]):
            with self.assertRaises(ValueError):
                threshold.apply(policy, values)

    def test_unlabeled_input_preserves_ids_and_rejects_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "p.csv")
            frame = pd.DataFrame(dict(id=["001", "002"], probability=[.1, .9]))
            frame.to_csv(path, index=False)
            self.assertEqual(list(threshold.load(path, training=False).id), ["001", "002"])
            frame.assign(target=[0, 1]).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                threshold.load(path, training=False)
            frame.assign(id=["a", "a"]).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                threshold.load(path, training=False)

    def test_archived_scores_and_threshold_hashes(self):
        saved = read(Path(threshold_study.__file__).with_name("threshold-c108.json"))
        self.assertEqual(len(saved["panels"]), 6)
        self.assertEqual(threshold_study.summarize(saved["panels"]), saved["tasks"])
