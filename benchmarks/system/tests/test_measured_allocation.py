import json
from pathlib import Path
import unittest

from benchmarks.system.auto.reasoning import allocation


class MeasuredAllocation(unittest.TestCase):
    def setUp(self):
        path = Path(allocation.__file__).with_name("hardware.json")
        self.data = json.loads(path.read_bytes())

    def test_exact_pilot_decision(self):
        result = allocation.audit(self.data)
        self.assertEqual(
            result["schedule"]["10"],
            ["remote-hist", "remote-extra", "remote-cat-cpu"],
        )
        self.assertAlmostEqual(result["follow_up_rmse"]["remote-hist"], 3.20208, 5)
        self.data["confirmation"]["remote-hist"]["measurements"][0]["rmse"] = 20
        self.assertEqual(allocation.audit(self.data)["schedule"], result["schedule"])

    def test_reject_different_rows_and_after_the_fact_changes(self):
        trial = self.data["pilot"]["remote-extra"]["measurements"][1]
        trial["test"] = "different"
        with self.assertRaisesRegex(ValueError, "Unequal"):
            allocation.audit(self.data)
        self.setUp()
        self.data["schedule"]["60"].pop()
        with self.assertRaisesRegex(ValueError, "Selection"):
            allocation.audit(self.data)
