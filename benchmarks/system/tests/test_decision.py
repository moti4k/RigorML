import unittest

import numpy as np

from ml_system import decision
from ml_system.task import Task


class DecisionTests(unittest.TestCase):
    def test_decision_is_distinct_from_probability(self):
        task = Task("binary", "y", "f1", "iid")
        y = np.tile([0, 0, 0, 1], 3)
        p = np.where(y, .31, .12)
        x = np.column_stack([1-p, p])
        forecasts = dict.fromkeys("abc", x)
        result = decision.choose(task, y, np.arange(2), [4]*3, forecasts)
        rule = result["options"][result["selected"]]["rule"]
        self.assertEqual(rule["threshold"], .2)
        self.assertEqual(result["transfer_gain"], 1.)
        np.testing.assert_array_equal(decision.combine(task, forecasts.values(), rule), x)
        np.testing.assert_array_equal(decision.decisions(x, rule), y)
        self.assertEqual(decision.decisions(np.array([[.8, .2]]), rule)[0], 0)

    def test_dont_choose_on_a_lucky_fold(self):
        task = Task("group", "y", "rmse", "group", group="unit")
        y = np.zeros(9)
        forecasts = dict(a=np.repeat([0., 0., 4.], 3), b=np.repeat([3., 3., -4.], 3),
                         c=np.repeat(8., 9))
        r = decision.choose(task, y, None, [3]*3, forecasts)
        self.assertGreater(r["pooled_gain"], 0)
        self.assertIn("no_transfer_majority", r["reasons"])
        self.assertEqual(r["selected"], r["incumbent"])
        for row in r["transfer"]:
            self.assertNotIn(row["evaluate"], row["train"])

    def test_time_prefix_is_fixed_even_when_future_labels_change(self):
        task = Task("forward", "y", "rmse", "time", time="day")
        values = {k: np.full(15, i) for i, k in enumerate("abc")}
        y = np.linspace(0, 2, 15)
        first = decision.choose(task, y, None, [5]*3, values)
        y[5:] = -10
        second = decision.choose(task, y, None, [5]*3, values)
        for field in ("incumbent", "pooled"):
            self.assertEqual(first["transfer"][0][field], second["transfer"][0][field])
        self.assertEqual([p["train"] for p in first["transfer"]], [[0], [0, 1]])

    def test_multiclass_temperature_and_log_targets(self):
        task = Task("multiclass", "y", "log_loss", "iid")
        p = np.array([[.8, .2, 0.]])
        out = decision.combine(task, [p]*3, {"parts": [1, 0, 0], "temperature": 1.4})
        self.assertLess(out[0, 0], p[0, 0])
        self.assertAlmostEqual(out.sum(), 1.)
        with self.assertRaises(ValueError):
            decision.combine(task, [p*2]*3, {"parts": [1, 0, 0]})
        for metric, shift in [("log_rmse", 0), ("rmsle", 1)]:
            task = Task("multiple", ["u", "v"], metric, "iid")
            one, nine = [np.full((2, 2), v-shift) for v in (1, 9)]
            pair = decision.combine(task, [one, nine, one], {"parts": [1, 1, 0], "log_space": True})
            np.testing.assert_allclose(pair, 3-shift)

    def test_complete_predictions_and_ties(self):
        task = Task("ties", "y", "rmse", "iid")
        targets = np.arange(9)
        forecasts = dict.fromkeys("abc", targets)
        output = decision.choose(task, targets, None, [3]*3, forecasts)
        self.assertEqual(output["selected"], 0)
        for sizes in ([2]*3, [0, 4, 5], [4, 5]):
            with self.assertRaises(ValueError):
                decision.choose(task, targets, None, sizes, forecasts)
