"""Local orchestration tests. No network, Codex sessions, agent evaluations or ML fits."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ml_system.auto import team

EXAMPLE = Path(__file__).resolve().parents[3] / "examples/auto/team.json"


def record(req, timeout):
    return {k: req["role"] for k in team.FIELDS}, dict(
        usage=[
            dict(
                input_tokens=500,
                cached_input_tokens=350,
                output_tokens=200,
                reasoning_output_tokens=90,
            )
        ]
    )


class TeamTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "run"
        self.card = team.parse(EXAMPLE)
        self.spec = team.prepare(self.card, profile="team", tokens=180000)

    def cli(self, *args):
        p = argparse.ArgumentParser()
        team.bind(p.add_subparsers())
        out = StringIO()
        with redirect_stdout(out):
            team.main(p.parse_args(["team", str(EXAMPLE), "--tokens", "180000", *args]))
        return json.loads(out.getvalue())

    def test_local_by_default(self):
        with patch.object(team.lab_agents, "codex", side_effect=AssertionError) as host:
            self.assertEqual(self.cli()["profile"], "deep")
            self.assertNotIn("source_notes", self.cli("--packet", "solver")["packet"])
            self.assertIn("source_notes", self.cli("--packet", "reader")["packet"])
            with self.assertRaises(ValueError):
                self.cli("--packet", "lead")
            host.assert_not_called()

    def test_high_effort_not_downgraded(self):
        spec = team.prepare(self.card, profile="team", reasoning="high", tokens=27000)
        self.assertEqual(spec["profile"], "quick")
        self.assertEqual(spec["settings"]["solver"]["reasoning"], "high")
        self.assertTrue(spec["reasons"])
        with self.assertRaises(ValueError):
            team.prepare(self.card, tokens=50)

    def test_preserve_critique_before_dropping_to_solo(self):
        spec = team.prepare(self.card, tokens=95000)
        self.assertEqual(spec["waves"], [["solver"], ["critic"], ["lead"]])
        self.assertTrue(any("Notes withheld" in msg for msg in spec["reasons"]))
        for role in spec["settings"]:
            self.assertNotIn(
                self.card["notes"][0]["id"], team.compact(team.request(spec, role, {}))
            )
        self.assertNotIn("reader", spec["allowances"])

    def test_effort_overrides_and_independent_packets(self):
        self.card["roles"] = dict(lead=dict(model="preferred", reasoning="high"))
        s = team.prepare(
            self.card | dict(signals=["stalled"]), tokens=175000, model="inherited"
        )
        self.assertEqual(s["profile"], "team")
        self.assertEqual(s["settings"]["lead"]["model"], "preferred")
        self.assertEqual(
            s["settings"]["reader"], dict(model="inherited", reasoning="medium")
        )
        for role in ("solver", "specialist"):
            r = team.request(s, role, {"reader": {"secret": "no"}})
            self.assertEqual(set(r["packet"]), {"task"})
        s = team.prepare(self.card | dict(signals=["routine"], notes=[]), tokens=175000)
        self.assertEqual(
            s["settings"], {"solver": dict(model=None, reasoning="medium")}
        )

    def test_blind_exclusions(self):
        self.card["mode"] = "blind"
        with self.assertRaisesRegex(ValueError, "Blind"):
            team.prepare(self.card, tokens=180000)
        self.card["notes"] = []
        with self.assertRaisesRegex(ValueError, "Blind"):
            team.prepare(self.card, tokens=180000, study={"metric": "rmse"})
        s = team.prepare(self.card, profile="team", tokens=180000)
        self.assertNotIn("reader", s["settings"])
        for role in s["settings"]:
            self.assertIn(
                "No retrieval", team.request(s, role, {})["packet"]["task"]["boundary"]
            )

    def test_names_and_duplicates(self):
        card = self.card
        card["notes"] *= 2
        card["observations"] *= 2
        self.assertEqual(team.prepare(card, profile="team", tokens=180000), self.spec)
        for option in (
            dict(roles={"new": {}}),
            dict(roles={"lead": {"model": ""}}),
            dict(signals=["oops"]),
            dict(raw_transcript="never"),
        ):
            with self.assertRaises(ValueError):
                team.prepare(card | option, tokens=180000)
        card["notes"][1] = card["notes"][1] | dict(limit="conflict")
        with self.assertRaises(ValueError):
            team.prepare(card, tokens=180000)

    def test_two_parallel_branches_and_serial_decision(self):
        seen = {}
        ready = threading.Barrier(2, timeout=4)

        def run(req, timeout):
            role = req["role"]
            if role in ("solver", "specialist"):
                ready.wait()
            seen[role] = req["packet"]
            return record(req, timeout)

        r = team.execute(self.spec, self.root, runner=run, parallel=2)
        self.assertEqual(r["state"], "complete")
        self.assertEqual(r["known_tokens"], 3500)
        self.assertEqual(r["known_usage"]["reasoning_output_tokens"], 450)
        self.assertEqual(r["remaining"], 146500)
        self.assertEqual(
            set(seen["critic"]["unverified_proposals"]),
            {"specialist", "reader", "solver"},
        )
        self.assertIn("critic", seen["lead"]["unverified_proposals"])
        self.assertNotIn("source_notes", seen["lead"])
        self.assertEqual(r["advice"]["decision"], "lead")
        self.assertEqual(r, team.execute(self.spec, self.root, runner=None))
        self.assertEqual(r, self.cli("--profile", "team", "--status", str(self.root)))

    def test_optional_breakdown_and_required_totals(self):
        def partial(req, timeout):
            answer, cost = record(req, timeout)
            if req["role"] == "reader":
                del cost["usage"][0]["reasoning_output_tokens"]
            return answer, cost

        r = team.execute(self.spec, self.root, runner=partial)
        self.assertEqual(r["known_tokens"], 3500)
        self.assertIsNone(r["known_usage"]["reasoning_output_tokens"])
        self.assertEqual(r["known_usage"]["cached_input_tokens"], 1750)
        for incomplete in [dict(input_tokens=42), dict(output_tokens=0)]:
            with self.assertRaises(KeyError):
                team.checked_usage(incomplete)
        with self.assertRaises(ValueError):
            team.checked_usage(
                dict(input_tokens=2, output_tokens=2, cached_input_tokens=3)
            )

    def test_unknown_usage_prevents_further_dispatch(self):
        for i, runner in enumerate(
            (
                lambda *a: ({}, dict(usage=[])),
                lambda *a: ({}, dict(usage=[{}, {}])),
                lambda *a: 1 / 0,
            )
        ):
            root = self.root / str(i)
            state = team.execute(self.spec, root, runner=runner)
            self.assertIsNone(state["remaining"])
            self.assertEqual(state["state"], "paused")
            self.assertEqual(list(state["history"]), ["solver"])
            self.assertEqual(state, team.execute(self.spec, root, runner=None))

    def test_observed_excess_pauses(self):
        def expensive(req, timeout):
            ans, cost = record(req, timeout)
            cost["usage"][0]["input_tokens"] = 90000
            return ans, cost

        state = team.execute(self.spec, self.root, runner=expensive)
        self.assertEqual(state["state"], "paused")
        self.assertEqual(state["known_tokens"], 90200)
        self.assertEqual(list(state["history"]), ["solver"])
        self.assertGreater(state["needed"], state["remaining"])
        self.assertEqual(
            state, self.cli("--profile", "team", "--status", str(self.root))
        )

    def test_bad_output_still_charged(self):
        def verbose(req, timeout):
            ans, cost = record(req, timeout)
            ans["decision"] = "  "
            return ans, cost

        r = team.execute(self.spec, self.root, runner=verbose)
        self.assertEqual(r["known_tokens"], 700)
        self.assertEqual(r["state"], "paused")

    def test_interrupt_resume_and_pin(self):
        with patch.object(team, "call", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                team.execute(self.spec, self.root, runner=record)
        team.call(self.root, team.request(self.spec, "solver", {}), 60, record)

        def rest(req, timeout):
            self.assertNotEqual(req["role"], "solver")
            return record(req, timeout)

        self.assertEqual(
            team.execute(self.spec, self.root, runner=rest)["state"], "complete"
        )
        with self.assertRaisesRegex(ValueError, "Changed plan"):
            team.execute(self.spec | dict(tokens=175000), self.root, runner=record)

    def test_unresolved_reservation_and_lock(self):
        def interrupted(*a):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            team.execute(self.spec, self.root, runner=interrupted)
        result = team.execute(self.spec, self.root, runner=record)
        self.assertEqual(result["history"]["solver"]["state"], "unresolved")
        (self.root / "dispatch.lock").touch()
        with self.assertRaises(FileExistsError):
            team.execute(self.spec, self.root, runner=record)

    def test_summary_from_paired_losses(self):
        r = dict(
            scope="Development diagnostics only.",
            metric="log_loss",
            pooled=dict(hist=3.0, tree=2.0),
            folds=[
                dict(rows=2, scores=dict(hist=x, tree=y))
                for x, y in [(7.0, 2.0), (1.0, 2.0), (1.0, 2.0)]
            ],
            comparisons=[
                dict(
                    method="tree",
                    control="hist",
                    wins=1,
                    ties=0,
                    losses=2,
                    change=-1.0,
                    omitted_change=[-2.0, 1.0],
                )
            ],
            private="secret",
        )
        item = team.contrast(r, "tree", "hist")
        self.assertNotIn("secret", team.compact(item))
        self.assertEqual(item["rows"], 6)
        with self.assertRaises(ValueError):
            team.prepare(self.card, tokens=180000, study=item)
        s = team.prepare(self.card | dict(metric="log_loss"), tokens=180000, study=item)
        self.assertEqual(s["signals"], ["conflict", "fragile"])
        for change in (
            {"wins": 2, "losses": 1},
            {"wins": True},
            {"omitted_change": [0, 1]},
            {"change": 0.3},
        ):
            with self.assertRaises(ValueError):
                team.contrast(
                    r | dict(comparisons=[r["comparisons"][0] | change]), "tree", "hist"
                )

    def test_mock_cli_protocol(self):
        def fake(cmd, **kwargs):
            self.assertIn("--no-subagents", cmd)
            self.assertNotIn("--ignore-rules", cmd)
            self.assertIn('model_reasoning_effort="high"', cmd)
            answer, cost = record(dict(role="solver"), 240)
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text(
                json.dumps(answer)
            )
            return SimpleNamespace(
                stdout=json.dumps(dict(type="turn.completed", usage=cost["usage"][0])),
                returncode=0,
            )

        with patch.object(
            team.lab_agents.subprocess, "run", side_effect=fake
        ) as command:
            r = self.cli("--profile", "quick", "--execute", str(self.root))
            self.assertEqual(r["known_tokens"], 700)
            self.assertEqual(command.call_count, 1)
