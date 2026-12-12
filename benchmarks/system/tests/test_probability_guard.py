"""Independent checks for class floors, replay and row identity."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.optimize import brentq

from ml_system.probability_guard import alternatives, from_files, guard


class GuardTests(unittest.TestCase):
    def test_examples(self):
        base = [[.1, .6, .3], [0, 0, 1], [.25, .25, .5]]
        new = [[1, 0, 0], [.2, .8, 0], [.25, .25, .5]]
        out = guard(base, new)
        np.testing.assert_allclose(out, [[.55, .30, .15], [.1, .4, .5], [.25, .25, .5]])
        np.testing.assert_array_equal(out, guard(base, out))
        np.testing.assert_array_equal(out[-1], new[-1])
        self.assertEqual(new[0][0], 1)

    def test_independent_root_and_log_loss(self):
        rng = np.random.default_rng(42)
        for k in (2, 3, 10, 99, 300):
            base, p = rng.dirichlet(np.full(k, .1), size=(2, 50))
            values = guard(base, p)
            for x, y, z in zip(base, p, values, strict=True):
                t = brentq(lambda a: np.maximum(x/2, a*y).sum()-1, 0, 1+1e-12)
                np.testing.assert_allclose(z, np.maximum(x/2, t*y), rtol=0, atol=1e-12)
            self.assertTrue(np.all(values >= base/2))
            self.assertLessEqual(np.max(np.log(base)-np.log(values)), np.log(2)+1e-12)
            np.testing.assert_array_equal(values, guard(base, values))

    def test_invalid_or_drifting_control(self):
        for bad in ([[.2, .4]], [[1, 0, 0]], [[.5, np.nan]], [[-.1, 1.1]], [], [[1]]):
            with self.assertRaises(ValueError):
                guard([[.4, .6]], bad)
        with self.assertRaises(ValueError):
            alternatives({"1": {"linear": [[.5, .5]]}, "2": {"linear": [[.1, .9]]}})

    def test_csv_order_ids_and_zero_probabilities(self):
        with tempfile.TemporaryDirectory() as name:
            a, b = Path(name)/"a.csv", Path(name)/"b.csv"
            a.write_text("ID,A,B\n001,0.5,0.5\n002,0,1\n")
            b.write_text("ID,A,B\n001,1,0\n002,1,0\n")
            ids, cols, _, out = from_files(a, b, "ID")
            self.assertEqual((ids.tolist(), cols), (["001", "002"], ["A", "B"]))
            np.testing.assert_array_equal(out, [[.75, .25], [.5, .5]])
            for data in ("ID,A,B\n002,1,0\n001,1,0\n", "ID,B,A\n001,1,0\n002,1,0\n",
                         "ID,A,A\n001,1,0\n002,1,0\n", "ID,A,B\n001,1,0\n001,1,0\n",
                         "ID,A,B\n001,1,0,0\n002,1,0,0\n"):
                b.write_text(data)
                with self.assertRaises(ValueError):
                    from_files(a, b, "ID")
