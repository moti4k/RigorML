import unittest

import numpy as np

from benchmarks.system import confidence_audit
from ml_system import confidence
from ml_system.sealed import read


class ConfidenceTests(unittest.TestCase):
    def test_loss_accounting_and_empty_stratum(self):
        y = np.array(["a", "b", "b"])
        labels = np.array(["a", "b"])
        current = np.array([[1., 0.], [.99, .01], [.08, .92]])
        previous = np.array([[.6, .4], [.6, .4], [.2, .8]])
        report = confidence.compare(y, labels, current, previous, "control")
        self.assertEqual(report["changed_top_class"], 0)
        self.assertEqual(report["selected"]["high_confidence_rows"], 3)
        self.assertEqual(report["selected"]["high_confidence_errors"], 1)
        self.assertEqual(report["selected"]["bins"][-1]["upper"], 1)
        parts = report["by_reference_correctness"]
        self.assertGreater(parts["correct"]["gain_contribution"], 0)
        self.assertLess(parts["wrong"]["gain_contribution"], 0)
        self.assertAlmostEqual(sum(x["gain_contribution"] for x in parts.values()), report["log_loss_gain"])
        good = np.array([[1., 0.], [.2, .8], [.1, .9]])
        changed = confidence.compare(y, labels, previous, good, "control")
        self.assertEqual(changed["changed_top_class"], 1)
        self.assertIsNone(changed["by_reference_correctness"]["wrong"]["mean_gain"])

    def test_order_and_non_finite(self):
        p = np.array([[.1, .9], [.5, .5]])
        for labels, values in (([1, 0], p), ([0, 1], p*2), ([0, 1], p*np.nan), ([1, 2], p)):
            with self.assertRaisesRegex(ValueError, "probabilities"):
                confidence.profile([0, 1], labels, values)

    def test_archive(self):
        self.assertEqual(confidence_audit.verify(read(confidence_audit.ARTIFACT)), 17)
