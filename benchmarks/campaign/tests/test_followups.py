from copy import deepcopy
import unittest

from benchmarks.campaign import followups
from benchmarks.release import compare
from ml_system.sealed import read


class FollowupTests(unittest.TestCase):
    def test_population_and_cost(self):
        data = followups.build()
        self.assertEqual(data["coverage"]["measured"], 7)
        self.assertEqual(data["coverage"]["passing_all_seeds"], 4)
        self.assertEqual(data["C80"]["estimator_fits"], {"shared": 16, "independent": 24})
        self.assertFalse(data["C80"]["transfer"])
        self.assertEqual(data["C81"]["ties"], ["beans"])
        self.assertEqual(len(data["C81"]["guard_costs_mean_loss"]), 5)
        self.assertEqual(data["C82"]["seen_templates_in_pages"], 29)
        self.assertEqual(data["C83"]["groups"], 36)
        self.assertLess(data["C83"]["raw"], data["C83"]["local"])

    def test_reject_reused_templates_and_corrupted_forecasts(self):
        audit = deepcopy(read(followups.C83))
        audit["folds"][1]["errors"][0][3] = audit["folds"][0]["errors"][0][3]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            followups.verify_groups(audit)
        history = read(followups.C80)
        history["frozen"]["runs"]["independent/leaf"]["forecasts"]["41-selected.csv"] = "bad"
        with self.assertRaisesRegex(ValueError, "reuse"):
            followups.probabilities(history, read(followups.C81))

    def test_seventh_board_stays_separate(self):
        ref = compare.extra_reference()
        self.assertEqual(ref["board"]["positions"], [[24, 24], [23, 23], [20, 20]])
        self.assertEqual(len(ref["agents"]), 7)
        self.assertEqual(len(compare.build()["reference"]["boards"]), 6)
        self.assertAlmostEqual(compare.median(ref["agents"]["MLE-STAR-Pro-1.5"]["scores"]), .00663)
