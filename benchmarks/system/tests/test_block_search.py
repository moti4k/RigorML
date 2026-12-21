"""Shared block perturbations must preserve matched arms and re-run selection."""

import unittest
from ml_system.auto.block_search import stress


class BlockSearch(unittest.TestCase):
    def setUp(self):
        self.data = dict(
            blocks=["first", "second", "gap"],
            baseline=[1, 1, None],
            arms={"a": [2, 2, None], "b": [0, 0, 9]},
        )

    def test_exact_family_and_direction(self):
        r = stress(self.data)
        self.assertEqual(r["patterns"], 4)
        self.assertEqual(r["omitted_blocks"], 1)
        self.assertEqual(r["fixed_exceedances"], 1)
        self.assertEqual(r["search_exceedances"], 2)
        self.assertEqual(r["worst_gain_after_one_block_removed"], 1)
        self.assertFalse(r["independent_confirmation"])

    def test_tied_arms_share_signs(self):
        self.data["arms"]["b"] = [2, 2, None]
        r = stress(self.data)
        self.assertEqual(r["tied_for_best"], 2)
        self.assertEqual(r["fixed_fraction"], r["search_fraction"])
        self.assertEqual(r["selected"], "a")

    def test_monte_carlo_reproducibility(self):
        d = dict(
            blocks=list(map(str, range(40))),
            baseline=[0] * 40,
            arms={"a": [1, -1] * 20, "b": [-1, 1] * 20},
        )
        r = stress(d, draws=500, seed=24)
        self.assertEqual(stress(d, draws=500, seed=24), r)
        self.assertEqual(r["search_fraction"], 1)
        self.assertFalse(r["beats_baseline"])
        self.assertFalse(r["exhaustive"])

    def test_missing_arms_and_unpaired_inputs(self):
        for change in (
            dict(blocks=["a", "b", "a"]),
            dict(arms={}),
            dict(arms={"x": [1, 2]}),
            dict(arms={"x": [None, 4, 0]}),
            dict(arms={"x": [True, 3, 2]}),
            dict(baseline=[0, 0, float("inf")]),
        ):
            with self.assertRaises(ValueError):
                stress(dict(self.data, **change))
