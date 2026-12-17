"""Recompute the registered policy and check the exploratory removals separately."""

import hashlib
import json
from pathlib import Path
import unittest

from benchmarks.system.auto.loss_review import report


class LossReview(unittest.TestCase):
    def setUp(self):
        folder = Path(report.__file__).parent
        self.raw = (folder / "choices.json").read_bytes()
        self.result = json.loads((folder / "results.json").read_bytes())

    def test_decisions(self):
        data = report.summarize(self.raw, self.result)
        self.assertEqual(data["counts"]["refits"], 41)
        self.assertEqual(data["counts"]["changed_vs_shrink"], 6)
        self.assertEqual(data["counts"]["changed_vs_weight"], 7)
        w = data["contrasts"]["weight"]
        self.assertEqual([w[k] for k in ("wins", "ties", "losses")], [3, 5, 3])
        self.assertLess(w["interval"][0], 0)
        self.assertEqual(
            set(data["contrasts"]["gap_only"]["nonzero"]), {"sonar", "new_thyroid"}
        )

    def test_invalid_choice_even_if_resealed(self):
        plan = json.loads(self.raw)
        plan["tasks"]["sonar-732"]["proposal"] = "weight"
        raw = json.dumps(plan).encode()
        with self.assertRaises(ValueError):
            report.summarize(raw, self.result)
        self.result["receipt"] = hashlib.sha256(raw).hexdigest()
        with self.assertRaises(ValueError):
            report.summarize(raw, self.result)
