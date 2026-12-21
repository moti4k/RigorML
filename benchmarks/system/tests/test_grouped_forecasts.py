import unittest

import numpy as np

from ml_system.auto.forecast_value import evaluate, read


class Groups(unittest.TestCase):
    def test_group_sum_and_exclusion(self):
        y = np.zeros(6)
        a = np.array([0.5, 0.1, 0.2, 0.3, 0.2, 0.7])
        b = np.array([0.1, 0.2, 0.5, 0.5, 0.2, 0.3])
        groups = np.array(["changed", "same", "same", "same", "unknown", "changed"])
        r = evaluate([1, 1, 2, 2, 3, 3], y, a, b, "binary", groups=groups)
        self.assertAlmostEqual(
            sum(g["contribution"] for g in r["groups"]), r["candidate"]["delta"]
        )
        for g in r["groups"]:
            keep = groups != g["group"]
            self.assertAlmostEqual(g["without_group"], np.mean((b * b - a * a)[keep]))
        self.assertLess(r["candidate"]["delta"], 0)
        self.assertGreater(r["groups"][0]["without_group"], 0)

    def test_optional_group_csv(self):
        for extra, value in [("", ""), (",swapped", ",0")]:
            raw = f"id,date,target,reference,candidate{extra},group\na,2026-01-01,1,.3,.4{value},test\n".encode()
            r = read(raw, "binary")
            self.assertIsNone(r["groups"][0]["without_group"])
            self.assertEqual("symmetry" in r, bool(extra))
            with self.assertRaises(ValueError):
                read(raw.replace(b"test", b""), "binary")

    def test_invalid_labels(self):
        for groups in [["a", "b"], ["a "], [1], [None]]:
            with self.assertRaises(ValueError):
                evaluate([1], [0], [1], [2], "signed", groups=groups)
