"""Both estimator fitting and the choice of estimator obey publication time."""

import unittest
import numpy as np
from benchmarks.system.auto.synthesis import temporal
from benchmarks.system.auto.synthesis.temporal import transfer as t


class Transfer(unittest.TestCase):
    def setUp(self):
        self.y = np.random.default_rng(313).poisson(25, t.TEST.stop).astype(float)

    def test_available_includes_latest_published_label(self):
        for delay in (1, 24, 168):
            for block in (t.FIT, t.DEV):
                self.assertEqual(t.available(block, delay).stop - 1, block.stop - delay)
        for delay in (-1, 0, True, 169):
            with self.assertRaises(ValueError):
                t.available(t.DEV, delay)

    def test_unavailable_labels_cannot_change_predictions_or_choice(self):
        delay = 24
        reference = t.forecasts(self.y, delay)
        score = t.evaluate(self.y, delay, verify=True)
        for start in (t.DEV.start, t.TEST.start):
            changed = self.y.copy()
            changed[start - delay + 1 :] += 1000
            preds = t.forecasts(changed, delay)
            for k, v in reference.items():
                self.assertEqual(v[start], preds[k][start])
            if start == t.TEST.start:
                after = t.evaluate(changed, delay, verify=False)
                for k in ("dev", "control", "search"):
                    self.assertEqual(score[k], after[k])
                self.assertNotEqual(score["test"], after["test"])

    def test_published_results_use_development_choices(self):
        import json
        from pathlib import Path

        results = json.loads(
            Path(temporal.__file__).with_name("results.json").read_text()
        )
        for delay, series in results["series"].items():
            for row in series.values():
                for k, options in (
                    ("control", t.CONTROL),
                    ("search", t.CONTROL + t.EXTRA),
                ):
                    self.assertEqual(row[k], min(options, key=row["dev"].get))
            summary = t.summarize(list(series.values()))
            expected = results["summary"][delay]
            self.assertEqual(summary["n"], expected["n"])
            for name, metrics in summary["comparisons"].items():
                for k, val in metrics.items():
                    self.assertAlmostEqual(val, expected["comparisons"][name][k])
