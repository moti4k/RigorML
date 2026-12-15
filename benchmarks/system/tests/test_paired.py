from pathlib import Path
import tempfile
import unittest

import numpy as np

from ml_system.paired import compare, contributions, summarize


class PairedTests(unittest.TestCase):
    def test_group_rmse_matches_naive_row_expansion(self):
        groups = np.array([3, 1, 0, 0, 3, 0])
        y = np.array([1., 0, 3., 1., 2., 4.])
        a, b = y**2, (y-1)**2
        report = summarize(a, b, groups, "rmse", draws=100)
        self.assertAlmostEqual(report["baseline"], np.sqrt(a.mean()))
        self.assertEqual(report["units"], 3)
        samples = np.random.default_rng(81).integers(3, size=(100, 3))
        data = [np.where(groups == unit)[0] for unit in np.unique(groups)]
        gains = []
        for sample in samples:
            rows = np.concatenate([data[g] for g in sample])
            gains.append(np.sqrt(a[rows].mean())-np.sqrt(b[rows].mean()))
        np.testing.assert_allclose(np.quantile(gains, [.025, .975]), report["interval95"])

    def test_thresholds_and_float_ties(self):
        a = np.ones(10)
        unit = np.arange(10)
        self.assertEqual(summarize(a, a+1e-15, unit, "mae")["decision"], "tied_score")
        self.assertEqual(summarize(a, a*.99, unit, "mae", margin=.1)["decision"], "uncertain")
        self.assertEqual(summarize(a, a*.5, unit, "mae")["decision"], "supports_candidate")
        self.assertEqual(summarize(a, a*.5, unit, "accuracy")["decision"], "supports_baseline")
        with self.assertRaises(ValueError):
            summarize(a, a, unit*0, "rmse")
        with self.assertRaises(ValueError):
            summarize(a, a, unit, "rmse", margin=-1)

    def test_multiclass_files(self):
        with tempfile.TemporaryDirectory() as work:
            y, a, b = [Path(work)/name for name in ("truth", "a", "b")]
            y.write_text("id,label,g\n01,b,W\n02,a,W\n03,c,T\n")
            a.write_text("id,a,b,c\n01,0.5,0.25,0.25\n02,0.25,0.5,0.25\n03,0.5,0.25,0.25\n")
            b.write_text("id,a,b,c\n01,0.25,0.5,0.25\n02,0.5,0.25,0.25\n03,0.25,0.25,0.5\n")
            for metric, diff in [("accuracy", 1), ("log_loss", np.log(2)), ("brier", .5)]:
                report = compare(y, a, b, "id", "label", metric, "g")
                self.assertEqual(report["decision"], "supports_candidate")
                self.assertEqual(report["units"], 2)
                self.assertAlmostEqual(report["gain"], diff)
            b.write_text(a.read_text().replace("a,b,c", "c,b,a"))
            with self.assertRaisesRegex(ValueError, "Class order"):
                compare(y, a, b, "id", "label", "log_loss", "g")
            b.write_text(a.read_text().replace("01", "1"))
            with self.assertRaisesRegex(ValueError, "order"):
                compare(y, a, b, "id", "label", "log_loss", "g")
            with self.assertRaises(ValueError):
                contributions(np.array([[.5, .5]]), ["x"], "log_loss", ["a", "b"])

    def test_scalar_files_and_missing_values(self):
        with tempfile.TemporaryDirectory() as work:
            y, a, b = [Path(work)/name for name in ("truth", "a", "b")]
            y.write_text("id,y\n01,1\n02,0\n")
            a.write_text("id,y\n01,2\n02,-1\n")
            b.write_text(y.read_text())
            self.assertEqual(compare(y, a, b, "id", "y", "mae")["gain"], 1.)
            for bad in ("inf", "", "NaN"):
                b.write_text(a.read_text().replace("-1", bad))
                with self.assertRaises(ValueError):
                    compare(y, a, b, "id", "y", "rmse")

    def test_one_group_can_reverse_the_ranking(self):
        a = np.array([4., 4., 0., 0.])
        b = np.array([0., 0., 1., 1.])
        s = summarize(a, b, [1, 1, 2, 3], "rmse")["sensitivity"]
        self.assertAlmostEqual(s["largest_baseline_loss_share"], 1.)
        self.assertAlmostEqual(s["largest_candidate_loss_share"], .5)
        self.assertEqual(s["sign_reversals"], 1)
        np.testing.assert_allclose(s["leave_one_gain_range"], [-1., np.sqrt(8/3)-np.sqrt(1/3)])
        s = summarize(np.ones(3), np.array([1., 0., 1.]), [1, 1, 2], "accuracy")["sensitivity"]
        self.assertIsNone(s["largest_baseline_loss_share"])
        self.assertEqual(s["largest_candidate_loss_share"], 1.)
