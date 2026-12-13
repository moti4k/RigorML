import json
import unittest

import numpy as np
import pandas as pd

from ml_system.discovery import MAX_CLASSES, MAX_NOTES, MAX_ROWS, PAIR_COLUMNS, TEXT_COLUMNS, analyze


def describe(frame, **kwargs):
    result = analyze(frame, target="y", metric="rmse", task="regression", **kwargs)
    json.dumps(result, allow_nan=False)
    return result


class DiscoveryTests(unittest.TestCase):
    def test_nonlinear_effect_and_weak_linear_control_on_a_late_column(self):
        rng = np.random.default_rng(42)
        n = MAX_ROWS + 256
        frame = pd.DataFrame(rng.standard_normal((n, 64)), columns=[f"noise{i}" for i in range(64)])
        x = rng.uniform(-1, 1, n)
        frame["z"] = x
        frame["y"] = x ** 2 + rng.normal(0, .01, n)
        report = describe(frame)
        self.assertEqual(report, describe(frame[frame.columns[::-1]]))
        coverage = report["coverage"]
        self.assertEqual(coverage["screened_columns"], 65)
        self.assertEqual(coverage["sampled_rows"], MAX_ROWS)
        self.assertEqual(coverage["pairs_checked"], PAIR_COLUMNS * (PAIR_COLUMNS - 1) // 2)
        self.assertEqual(coverage["possible_pairs"], 65 * 64 // 2)
        self.assertIn("z", coverage["pair_columns"])
        rec = report["columns"]["z"]
        self.assertIn("nonlinear", rec["flags"])
        self.assertLess(abs(rec["pearson"]), .1)
        self.assertGreater(rec["distance_correlation"], .3)
        self.assertGreater(rec["bin_gain"], rec["linear_gain"] + .5)
        self.assertTrue(all(o["summary"] and o["ablation"] for o in report["observations"]))

    def test_joint_xor_has_both_ablations_and_additive_control(self):
        rng = np.random.default_rng(42)
        x, z = rng.integers(2, size=(2, 400))
        frame = pd.DataFrame(dict(x=x, z=np.where(z, "one", "two"), y=x ^ z))
        report = analyze(frame, target="y", metric="auc", task="classification")
        self.assertEqual(report["probe"]["loss"], "brier")
        self.assertIn("interaction", report["traits"])
        hit = report["interactions"][0]
        self.assertEqual(hit["columns"], ["x", "z"])
        self.assertGreater(hit["relative_gain"], .8)
        self.assertEqual(set(hit["control_losses"]), {"without_left", "without_right", "additive"})
        self.assertLess(hit["joint_loss"], min(hit["control_losses"].values()))

    def test_text_content_control_and_no_disclosed_values(self):
        y = np.arange(120) % 3
        frame = pd.DataFrame({
            f"review{j}": [f"private phrase token{label} value {i:04d} type{j}" for i, label in enumerate(y)]
            for j in range(TEXT_COLUMNS + 2)})
        frame["y"] = [f"class{label}" for label in y]
        result = analyze(frame, target="y", metric="log_loss", task="classification")
        self.assertIn("text-input", result["traits"])
        self.assertEqual(result["coverage"]["eligible_text_columns"], TEXT_COLUMNS + 2)
        self.assertEqual(len(result["coverage"]["lexical_columns"]), TEXT_COLUMNS)
        for col in result["coverage"]["lexical_columns"]:
            self.assertGreater(result["columns"][col]["lexical_gain"], .5)
            self.assertIn("lexical_signal", result["columns"][col]["flags"])
            self.assertIsNone(result["columns"][col]["pearson"])
        serialized = json.dumps(result, allow_nan=False)
        for value in ("private phrase", "class0", "token1"):
            self.assertNotIn(value, serialized)

    def test_time_shift_missingness_nonfinite_and_reversal(self):
        n = 400
        x = np.tile(np.arange(-10., 10.), n // 20)
        early = np.arange(n) < 300
        y = np.where(early, x, -x)
        frame = pd.DataFrame(dict(day=np.arange(n), x=x, y=y,
                                  source=np.where(early, "private-old", "private-new"),
                                  missing=np.where(y > 0, np.nan, 0.),
                                  bad=np.where(early, 0., -np.inf),
                                  unknown=pd.array([pd.NA] * n, dtype="Float64")))
        before = frame.copy(deep=True)
        report = describe(frame, time="day")
        pd.testing.assert_frame_equal(before, frame)
        columns = report["columns"]
        self.assertNotIn("day", columns)
        self.assertIn("sign_reversal", columns["x"]["flags"])
        self.assertEqual(columns["source"]["unseen_fraction"], 1.)
        self.assertIn("shift", columns["source"]["flags"])
        self.assertIn("informative_missingness", columns["missing"]["flags"])
        self.assertEqual(columns["bad"]["nonfinite"], 100)
        self.assertEqual(columns["bad"]["missing_delta"], 1.)
        self.assertEqual(columns["unknown"]["missing"], n)
        self.assertNotIn("private-new", json.dumps(report))

    def test_group_split_and_strict_joint_boundary(self):
        frame = pd.DataFrame(dict(day=np.repeat(np.arange(20), 8),
                                  entity=np.tile([f"person{i}" for i in range(8)], 20),
                                  x=np.tile(np.arange(8), 20), y=np.arange(160)))
        grouped = describe(frame, group="entity")
        self.assertEqual(grouped["units"]["groups_in_both_slices"], 0)
        self.assertEqual(grouped["coverage"]["fit_population"], 120)
        joint = describe(frame, group="entity", time="day")
        self.assertEqual(joint["split"], "time_group")
        self.assertEqual(joint["coverage"]["purged_rows"], 120)
        self.assertEqual(joint["coverage"]["fit_rows"], 0)
        self.assertFalse(joint["probe"]["eligible"])
        self.assertIn("limited_support", [o["kind"] for o in joint["observations"]])
        self.assertNotIn("person1", json.dumps(joint))

    def test_repeated_features_conflicts_and_target_proxies(self):
        x = np.tile(np.arange(20), 10)
        y = np.arange(len(x)) % 3
        frame = pd.DataFrame(dict(x=x, copy=x, y=y, t=np.arange(len(y))), index=np.arange(len(y)) // 2)
        report = describe(frame, time="t")
        duplicates = report["duplicates"]
        self.assertEqual(duplicates["excess_rows"], 180)
        self.assertEqual(duplicates["conflicting_signatures"], 20)
        self.assertEqual(duplicates["check_rows_seen_in_fit"], 50)
        self.assertEqual(report["columns"]["x"]["copy_of"], "copy")
        proxy = describe(frame.assign(leak=y * 4 + 8, serial=np.arange(len(y))))
        self.assertIn("target_proxy", proxy["columns"]["leak"]["flags"])
        self.assertIn("possible_identifier", proxy["columns"]["serial"]["flags"])
        self.assertFalse({"serial", "leak"} & set(proxy["coverage"]["pair_columns"]))

    def test_rank_diagnostic_detects_linear_combinations(self):
        x = np.linspace(-1, 1, 200)
        report = describe(pd.DataFrame(dict(a=x, b=x * 2, c=x + 1, y=x ** 2)))
        self.assertAlmostEqual(report["geometry"]["effective_rank"], 1.)
        self.assertIn("redundancy", report["traits"])

    def test_too_many_outcomes_skips_expensive_probes_and_counts_omissions(self):
        n = MAX_CLASSES + 1
        frame = pd.DataFrame({f"constant{i}": np.zeros(n) for i in range(MAX_NOTES + 2)})
        frame["y"] = np.arange(n)
        result = analyze(frame, target="y", metric="log_loss", task="classification")
        self.assertFalse(result["probe"]["eligible"])
        self.assertEqual(len(result["observations"]), MAX_NOTES)
        self.assertGreater(result["coverage"]["observations_omitted"], 0)
        self.assertEqual(result["coverage"]["pairs_checked"], 0)
        self.assertEqual(result["response"]["distinct"], n)

    def test_invalid_contracts_fail_closed(self):
        frame = pd.DataFrame(dict(x=np.arange(20), y=np.arange(20)))
        for bad in (frame.iloc[:3], frame[["y"]], frame.assign(y=np.inf), frame.assign(y=np.nan),
                    frame.assign(y=1), frame[["x", "x", "y"]]):
            with self.assertRaises(ValueError):
                describe(bad)
        for kwargs in ({"time": "y"}, {"group": "unknown"}, {"seed": -2}):
            with self.assertRaises(ValueError):
                describe(frame, **kwargs)
        with self.assertRaises(ValueError):
            describe(frame.assign(clock="NaT"), time="clock")


if __name__ == "__main__":
    unittest.main()
