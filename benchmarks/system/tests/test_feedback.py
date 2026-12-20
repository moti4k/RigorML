"""Information boundaries and measured selection on existing development folds."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.system.auto.decisions import stability, study
from benchmarks.system.tests.test_team import EXAMPLE
from ml_system.auto import blend_history, boost_study, feedback, team, trace
from ml_system.semantic import complementary


def sample(delay=0):
    return dict(
        scope="Development diagnostics only.",
        card=dict(task="series", time="hour", period=4, folds=10, delay=delay),
        metric="rmse",
        folds=[
            dict(
                origin=100 + 4 * i,
                available_before=100 + 4 * i - delay,
                rows=4,
                missing=0,
                scores=dict(a=0 if i < 4 else 3, b=1),
            )
            for i in range(10)
        ],
    )


class Replays(unittest.TestCase):
    def test_common_reference_precedes_every_suffix(self):
        names = study.PANELS["long374"]
        data = study.saved("long374")
        result = feedback.replay(data, names, 8, [4, 0, 1])
        diagnostic = feedback.compare_lags(result)
        self.assertTrue(diagnostic["different_controls"])
        self.assertEqual(diagnostic["common_initial"], "hist")
        self.assertEqual(diagnostic["extra_lags"], [4, 0, 1])
        for item in diagnostic["rules"].values():
            self.assertTrue(item["reversal_vs_own"])
            self.assertFalse(item["reversal_vs_common"])
            self.assertLess(max(item["change_vs_common"]), 0)
        for row in data["folds"][4:]:
            row["scores"]["hist"] += 5000
        changed = feedback.compare_lags(feedback.replay(data, names, 8, [1, 0, 4]))
        self.assertEqual(changed["common_initial"], diagnostic["common_initial"])
        single = feedback.compare_lags(feedback.replay(sample(), ["a", "b"], 4, [0]))
        self.assertFalse(single["different_controls"])
        self.assertFalse(single["rules"]["rolling"]["reversal_vs_common"])

    def test_completed_labels_only(self):
        def paths(report):
            res = feedback.replay(report, ["a", "b"], 4, [1], detail=True)
            self.assertEqual(res["base_lag"], 1)
            return res["scenarios"][0]["rules"]

        report = sample(delay=1)
        original = paths(report)
        self.assertEqual(original["expanding"]["choices"][:3], ["a"] * 3)
        self.assertEqual(original["expanding"]["choices"][3], "b")
        for changed in report["folds"][4:]:
            changed["scores"] = dict(a=2, b=1e8)
        altered = paths(report)
        for k in original:
            self.assertEqual(original[k]["choices"][:3], altered[k]["choices"][:3])
        self.assertNotEqual(
            altered["expanding"]["choices"], original["expanding"]["choices"]
        )

    def test_unequal_coverage_and_exact_ties(self):
        case = sample()
        for row in case["folds"]:
            row.update(scores=dict(a=2, b=1))
        case["folds"][0].update(rows=1, missing=3, scores=dict(a=0, b=3))
        res = feedback.replay(case, ["a", "b"], 4, [0])["scenarios"][0]
        self.assertEqual(res["initial"], "b")
        for row in case["folds"]:
            row["scores"]["a"] = row["scores"]["b"]
        tied = feedback.replay(case, ["b", "a"], 4, [0])["scenarios"][0]
        self.assertEqual(tied["initial"], "b")
        self.assertEqual(tied["wins_after_adjacent_pair_removal"], {"b": 3})

    def test_invalid_clocks_and_lags(self):
        for lag in ([], [0, 0], [1.5], [True], [-1], [4]):
            with self.assertRaises(ValueError):
                feedback.replay(sample(), ["a", "b"], 4, lag)
        for part, key, value in [
            ("card", "groups", "entity"),
            ("card", "folds", 11),
            ("card", "time", None),
            ("card", "stride", 0),
            ("card", "horizon", 0),
            ("card", "period", True),
            ("fold", "missing", False),
            ("fold", "origin", 101),
            ("fold", "available_before", 99),
            ("fold", "missing", 2),
        ]:
            r = sample()
            target = r["card"] if part == "card" else r["folds"][0]
            target[key] = value
            with self.assertRaises(ValueError):
                feedback.replay(r, ["a", "b"], 4, [0])
        r = study.saved("frequent")
        r["folds"][-1]["train"] -= 1
        with self.assertRaisesRegex(ValueError, "contiguous"):
            feedback.replay(r, study.PANELS["frequent"], 8, [1])

    def test_cli_and_role_boundaries(self):
        cli = argparse.ArgumentParser()
        team.bind(cli.add_subparsers())
        args = [
            "team",
            str(EXAMPLE),
            "--study",
            str(study.ROOT / "long560.json"),
            "--panel",
            *study.PANELS["long560"],
            "--pilot-blocks",
            "8",
            "--feedback-lags",
            "0",
            "4",
        ]

        def run(*extra):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                team.main(cli.parse_args([*args, *extra]))
            return json.loads(buf.getvalue())

        with patch.object(team.lab_agents, "codex", side_effect=AssertionError):
            detailed = run("--evidence-only")
            self.assertEqual(
                len(
                    detailed["development"]["feedback"]["scenarios"][1]["rules"][
                        "fixed"
                    ]["choices"]
                ),
                56,
            )
            self.assertIn("lag_comparison", detailed["development"])
            slim = run("--packet", "solver")
            self.assertNotIn("choices", json.dumps(slim))
            self.assertNotIn("source_notes", json.dumps(slim))
            with tempfile.TemporaryDirectory() as tmp:
                card = Path(tmp) / "card.json"
                card.write_text('{"mode":"blind"}')
                args[1] = str(card)
                with patch.object(team, "parse", wraps=team.parse) as parse:
                    with self.assertRaisesRegex(ValueError, "blind"):
                        run("--evidence-only")
                    parse.assert_called_once_with(card)

    def test_reproduce_and_do_not_promote(self):
        data = study.check()
        self.assertFalse(study.decision(data)["follow_up"])
        base = study.transfer(data, 0, True)
        data["long560"]["blend"]["0"]["half"] *= 10000
        other = study.transfer(data, 0, True)
        for k in ("long275", "long560"):
            self.assertEqual(base[k]["pick"], other[k]["pick"])
            self.assertEqual(other[k]["fit"], ["long374"])


class Sensitivity(unittest.TestCase):
    def test_paired_omissions_keep_row_mass(self):
        rows = [
            dict(rows=n, scores=dict(a=x, b=1))
            for n, x in [(1, 3), (3, 0), (1, 0), (4, 0)]
        ]
        result = stability.contrast(rows, "a", "b", 2)
        self.assertAlmostEqual(result["change"], 0)
        self.assertEqual(result["halves"], [0.5, -1.0])
        self.assertEqual(result["omission_range"], [-1.0, 0.5])
        self.assertEqual(result["remaining_wins"], 1)
        self.assertEqual(result["windows"], 3)
        for width in (0, 4):
            with self.assertRaises(ValueError):
                stability.contrast(rows, "a", "b", width)


class Weights(unittest.TestCase):
    def test_projection_and_counterexamples(self):
        # First period chooses B with a raw weight of 3, second chooses A.
        x = [(1, 3, 1), (2, 0, 9), (3, 1e9, 1)]
        got = blend_history.weights(x, 2)
        self.assertAlmostEqual(got["equal_clip"], 0.5)
        self.assertEqual(got["equal"], 1)
        self.assertAlmostEqual(got["pooled_clip"], 3.5 / 15)
        self.assertAlmostEqual(got["pooled"], boost_study._blend(x, 2))
        for t in (1e-4, 2, 100):
            scaled = blend_history.weights(
                [(i, n * t * t, d * t * t) for i, n, d in x], 2
            )
            rev = blend_history.weights([(i, d - n, d) for i, n, d in x], 2)
            for k, v in got.items():
                self.assertAlmostEqual(v, scaled[k])
                self.assertAlmostEqual(1 - v, rev[k])
        self.assertEqual(set(blend_history.weights([(2, 0, 0)], 2).values()), {0.5})
        for n, d in ((1, 0), (0, -1), (np.nan, 1)):
            with self.assertRaises(ValueError):
                blend_history.weights([(2, n, d)], 2)

    def test_live_forecast_future_mutation(self):
        series = np.sin(np.arange(280) / 6)
        config = dict(period=6, cycle=3, folds=6, blend_delays=[0, 2])
        result = boost_study.series(series, **config)["folds"]
        series[-18:] += 1000
        changed = boost_study.series(series, **config)["folds"]
        for before, after in zip(result, changed, strict=True):
            self.assertAlmostEqual(
                before["scores"]["past_blend"], before["scores"]["blend_pooled_lag0"]
            )
            for name, value in before["blend_weights"].items():
                if name.endswith("lag2"):
                    self.assertEqual(value, after["blend_weights"][name])
        self.assertNotEqual(
            result[-1]["blend_weights"]["blend_pooled_lag0"],
            changed[-1]["blend_weights"]["blend_pooled_lag0"],
        )


class MeasurementGraph(unittest.TestCase):
    def test_exclude_task_and_control_negative_transfer(self):
        key = "observed:blend-long560-pooled-pooled_clip-0"
        self.assertTrue(trace.graph(keys=[key])["counts"]["verified_local_reports"])
        for x in (
            "uci-560",
            "seoul-bike-sharing",
            "https://archive.ics.uci.edu/dataset/560/seoul",
        ):
            with self.assertRaisesRegex(ValueError, "excluded"):
                trace.graph([x], keys=[key])
        text = "rolling model selection delayed feedback"
        full = [
            r
            for r in complementary(text)
            if r.get("comparison_group") == "feedback-rolling"
        ]
        self.assertEqual(len(full), 1)
        evidence = full[0]["matched_evidence"]
        self.assertEqual(len(evidence), 4)
        self.assertTrue(any(v["worse"] for v in evidence.values()))
        self.assertTrue(any(v["better"] for v in evidence.values()))
        reduced = complementary(text, exclude=["long560"])
        self.assertNotIn("long560", json.dumps(reduced))
        self.assertTrue(any("matched_evidence" in hit for hit in reduced))
