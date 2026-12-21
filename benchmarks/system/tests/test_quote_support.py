import unittest

import numpy as np

from ml_system.auto.quote_support import quote_support


class SupportTests(unittest.TestCase):
    def test_partial_bounds_different_support(self):
        z = quote_support(
            [[0.4, 0.6], [0.2, np.nan], [np.nan, 0.5]],
            [[0.5, 0.4], [0.6, 0.5], [0.2, np.nan]],
        )
        self.assertEqual(z["intents"], 3)
        self.assertEqual(z["common"]["rows"], 1)
        np.testing.assert_allclose(z["common"]["means"], [0.1, -0.2])
        a, b = z["by_scenario"]
        self.assertEqual([a["observed"], b["observed"]], [2, 1])
        np.testing.assert_allclose(a["bounds"], [-0.1, 0.7 / 3])
        np.testing.assert_allclose(b["bounds"], [-1.2 / 3, 0.8 / 3])
        self.assertFalse(z["execution_demonstrated"])

    def test_size_common_to_all_legs(self):
        z = quote_support(
            [[0.5, 0.5]] * 3,
            [[0.8, 0.9]] * 3,
            entry_size=[[2, 2], [9, 9], [7, 7]],
            exit_size=[[3, 3], [5, np.nan], [6, 2]],
            sizes=(2, 3),
        )
        self.assertEqual([d["rows"] for d in z["common_by_size"]], [2, 0])
        self.assertIsNone(z["common_by_size"][1]["means"])
        empty = quote_support([[np.nan]], [[np.nan]])["by_scenario"][0]
        self.assertEqual(empty, dict(observed=0, mean=None, bounds=[-1, 1]))

    def test_invalid_inputs(self):
        for v in [[], [1], [[1, 1]], [[np.inf]], [[1.01]], [[True]]]:
            with self.assertRaises(ValueError):
                quote_support(v, [[0]])
        for kw in [
            dict(sizes=(1,)),
            dict(entry_size=[[1]]),
            dict(entry_size=[[1]], exit_size=[[-1]]),
        ]:
            with self.assertRaises(ValueError):
                quote_support([[0.1]], [[0.2]], **kw)
