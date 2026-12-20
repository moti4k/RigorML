"""Arithmetic, decision routing and boundaries on synthetic development scores."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.system.tests.test_team import EXAMPLE
from ml_system.auto import team
from ml_system.auto.panel_evidence import development, risks, summarize


class Panels(unittest.TestCase):
    def setUp(self):
        self.folds = [
            dict(rows=2, scores=dict(a=2, b=1, c=4)),
            dict(rows=2, scores=dict(a=2, b=1, c=4)),
            dict(rows=9, missing=1, scores=dict(a=1, b=3, c=4)),
        ]
        self.report = dict(
            scope="Development diagnostics only.",
            metric="rmse",
            folds=self.folds,
            pooled=dict(a=(25 / 13) ** 0.5, b=(85 / 13) ** 0.5, c=4),
        )

    def test_prefix_replay_cannot_choose_with_future_scores(self):
        from ml_system.auto.panel_evidence import pilot_replay

        rows = [dict(rows=3, scores={"a": 1, "b": 2})] * 4
        later = [dict(rows=3, scores={"a": 3, "b": 0})] * 2
        a = pilot_replay("rmse", ["a", "b"], rows + later, [2, 4])
        self.assertEqual(a["stable_misses"], [2, 4])
        self.assertEqual(a["common_tail"]["rows"], 6)
        self.assertEqual([x["winner"] for x in a["picks"]], ["a", "a"])
        self.assertTrue(all(x["excess_percent"] is None for x in a["picks"]))
        self.assertEqual([x["excess"] for x in a["picks"]], [3, 3])
        self.assertIn(
            "shift", risks(dict(development(self.report, ["a", "b"]), pilot_replay=a))
        )
        for lengths in ([], [1], [4, 2], [2, 2], [2, 5], [2, True]):
            with self.assertRaises(ValueError):
                pilot_replay("rmse", ["a", "b"], rows + later, lengths)

    def test_largest_loss_and_paired_contribution_are_distinct(self):
        rows = [
            dict(rows=1, scores={"a": 100, "b": 100}),
            dict(rows=2, scores={"a": 1, "b": 3}),
        ]
        hit = summarize("rmse", ["a", "b"], rows)["influence"]
        self.assertEqual(hit["leader_loss"]["block"], 1)
        self.assertAlmostEqual(hit["leader_loss"]["absolute_share"], 10000 / 10002)
        self.assertEqual(hit["lead_over_runner_up"]["block"], 2)
        self.assertEqual(hit["lead_over_runner_up"]["absolute_share"], 1)
        zero = [dict(rows=1, scores={"a": 0, "b": 0})] * 2
        hit = summarize("log_loss", ["a", "b"], zero)["influence"]
        self.assertIsNone(hit["leader_loss"])
        self.assertIsNone(hit["lead_over_runner_up"])

    def test_pooled_against_block_and_omissions(self):
        summary = development(self.report, ["a", "b", "c"])
        self.assertEqual(summary["winner"], "a")
        self.assertEqual(summary["wins_by_block"], {"a": 1, "b": 2})
        self.assertEqual(summary["wins_after_omission"], {"a": 2, "b": 1})
        self.assertEqual(summary["missing"], 1)
        self.assertEqual(risks(summary), {"conflict", "fragile"})
        for h in [
            self.report | dict(scope="final"),
            self.report | dict(pooled=dict(a=1, b=2, c=4)),
        ]:
            with self.assertRaises(ValueError):
                development(h, ["a", "b"])
        with self.assertRaises(ValueError):
            development(self.report, ["a", "a"])

    def test_exact_ties_and_removal_of_influential_block(self):
        rows = [
            dict(rows=1, scores=dict(a=x, b=y)) for x, y in [(0.1, 0.2), (0.2, 0.1)]
        ]
        for names in [["a", "b"], ["b", "a"]]:
            s = summarize("log_loss", names, rows)
            self.assertEqual(s["winner"], names[0])
            self.assertEqual(s["tied_at_best"], names)
            self.assertIn("fragile", risks(s))
        rows.append(dict(rows=100, scores=dict(a=1e9, b=0)))
        self.assertEqual(summarize("log_loss", ["a", "b"], rows)["winner_changes"], 1)

    def test_preview_and_no_hidden_access(self):
        cli = argparse.ArgumentParser()
        team.bind(cli.add_subparsers())

        def run(card, *args):
            buf = StringIO()
            with redirect_stdout(buf):
                team.main(cli.parse_args(["team", str(card), *args]))
            return json.loads(buf.getvalue())

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            team.lab_agents, "codex", side_effect=AssertionError
        ) as model:
            path = Path(tmp) / "dev.json"
            path.write_text(json.dumps(self.report))
            opts = ("--study", str(path), "--panel", "a", "b", "c")
            result = run(EXAMPLE, *opts, "--evidence-only")
            self.assertEqual(result["signals"], ["conflict", "fragile"])
            estimate = run(EXAMPLE, *opts)
            self.assertEqual(estimate["profile"], "team")
            self.assertTrue(estimate["estimated_budget"])
            self.assertEqual(
                estimate["tokens"], estimate["reserve"] + estimate["planned"]
            )
            self.assertEqual(
                run(EXAMPLE, *opts, "--tokens", str(estimate["tokens"]))["waves"],
                estimate["waves"],
            )
            with self.assertRaises(ValueError):
                run(EXAMPLE, *opts, "--execute", str(Path(tmp) / "foo"))
            sealed = Path(tmp) / "blind.json"
            sealed.write_text('{"mode":"blind"}')
            with patch.object(team, "parse", wraps=team.parse) as parsed:
                with self.assertRaises(ValueError):
                    run(sealed, *opts, "--evidence-only")
                parsed.assert_called_once_with(sealed)
            model.assert_not_called()
