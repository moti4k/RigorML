"""Cross-check equivalent numeric partitions with a slow exact oracle."""

import unittest
import numpy as np
from ml_system.auto import split_twins


def oracle(x, q):
    hits = np.zeros(len(q), bool)
    matches = active = 0

    def cuts(col):
        vals = np.unique(col)
        return (vals[1:] + vals[:-1]) / 2

    for i in range(x.shape[1]):
        for j in range(i + 1, x.shape[1]):
            for left in cuts(x[:, i]):
                a = x[:, i] <= left
                if min(a.sum(), (~a).sum()) < 2:
                    continue
                for sign in (-1, 1):
                    for right in cuts(sign * x[:, j]):
                        b = sign * x[:, j] <= right
                        if np.array_equal(a, b):
                            other = q[:, j] <= right if sign == 1 else q[:, j] > -right
                            different = (q[:, i] <= left) != other
                            hits |= different
                            matches += 1
                            active += int(different.any())
    return matches, active, hits.sum()


class Twins(unittest.TestCase):
    def test_exact_threshold_on_decreasing_feature(self):
        x = [[0, 2], [0, 2], [2, 0], [2, 0]]
        self.assertEqual(split_twins.audit(x, [[2, 1]])["affected"], 0)
        self.assertEqual(split_twins.audit(x, [[0, 1]])["affected"], 1)

    def test_exact_oracle(self):
        for seed in range(25):
            rng = np.random.default_rng(seed)
            x = rng.integers(-2, 3, (12, 5))
            x[:, 2] = -x[:, 0]
            x[:, 3] = x[:, 1] * 3
            q = rng.integers(-8, 9, (15, 5)) * 0.5
            out = split_twins.audit(x, q)
            self.assertEqual(
                (
                    out["matching_partitions"],
                    out["disagreeing_partitions"],
                    out["affected"],
                ),
                oracle(x, q),
            )

    def test_never_needs_query_answers(self):
        x = np.repeat([[0, 0], [1, 1]], 50, axis=0)
        q = np.array([[0, 1], [1, 0], [0, 0]])
        out = split_twins.audit(x, q)
        self.assertEqual(out["affected"], 2)
        stats = split_twins.stress(x, x[:, 0], q)
        self.assertEqual(stats["status"], "same-fit-different-query")
        self.assertEqual(stats["changed_queries"], 2)
        self.assertEqual(stats["fits"], 3)
        self.assertEqual(
            split_twins.stress(x, x[:, 0], x)["status"], "no-change-observed"
        )
        self.assertEqual(split_twins.audit(x, x)["affected"], 0)

    def test_nondeterminism_is_distinct(self):
        draws = iter(range(3))

        class Model:
            def __init__(self):
                self.value = next(draws)

            def predict(self, x):
                return np.full(len(x), self.value)

        x = np.ones((4, 2))
        status = split_twins.stress(x, np.ones(4), x, trainer=lambda *_: Model())[
            "status"
        ]
        self.assertEqual(status, "unstable-repeat")

    def test_invalid_panels(self):
        with self.assertRaises(ValueError):
            split_twins.audit([[0, 1]] * 5, [[0, float("inf")]])
        with self.assertRaises(ValueError):
            split_twins.audit([[0, 1]] * 5, [[0, 1]], min_side=3)
        with self.assertRaises(ValueError):
            split_twins.stress([[0, 1]] * 5, [[0]] * 5, [[0, 1]])
