"""Local reasoning policies and panel scheduling, with no live model calls."""

import contextlib
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from ml_system.auto import team
from benchmarks.system.tests.test_team import EXAMPLE, record


def catalog():
    return {
        "models": [
            {
                "slug": name,
                "visibility": "list",
                "supported_reasoning_levels": [{"effort": x} for x in levels],
            }
            for name, levels in [
                ("primary", team.LEVELS),
                ("reader", ("high",)),
                ("older", ("medium", "high")),
            ]
        ]
    }


class EffortTests(unittest.TestCase):
    def setUp(self):
        self.card = team.parse(EXAMPLE) | dict(signals=["conflict", "fragile"])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "run"

    def plan(self, **kw):
        return team.prepare(
            self.card, **(dict(tokens=260000, model="primary", catalog=catalog()) | kw)
        )

    def test_quality_and_separate_model(self):
        self.card["roles"] = dict(reader=dict(model="reader"))
        plan = self.plan()
        self.assertEqual(plan["priority"], "quality")
        settings = plan["settings"]
        self.assertEqual(settings["solver"]["reasoning"], "xhigh")
        self.assertEqual(settings["reader"], dict(model="reader", reasoning="high"))
        self.assertEqual(settings["lead"]["reasoning"], "max")
        self.assertEqual(settings["critic"]["reasoning"], "max")
        self.assertTrue(plan["notices"])
        self.assertNotIn("catalog", team.compact(team.request(plan, "solver", {})))

    def test_reserve_max_for_combined_signals(self):
        for signals, expected in (
            ([], "high"),
            (["novel"], "xhigh"),
            (["stalled"], "xhigh"),
            (["novel", "routine"], "xhigh"),
            (["novel", "expensive"], "max"),
            (["stalled", "conflict"], "max"),
        ):
            self.card["signals"] = signals
            plan = self.plan(profile="team")
            self.assertEqual(plan["settings"]["lead"]["reasoning"], expected)
            self.assertNotIn(
                "ultra", [s["reasoning"] for s in plan["settings"].values()]
            )

    def test_explicit_and_unsupported(self):
        self.card["roles"] = dict(lead=dict(reasoning="ultra"))
        plan = self.plan(reasoning="medium")
        self.assertEqual(plan["settings"]["lead"]["reasoning"], "ultra")
        self.assertEqual(plan["settings"]["solver"]["reasoning"], "medium")
        with self.assertRaisesRegex(ValueError, "ultra"):
            self.plan(model="older")
        with self.assertRaisesRegex(ValueError, "catalog"):
            self.plan(model="missing")
        with self.assertRaises(ValueError):
            self.plan(reasoning="persistent")

    def test_auto_is_bounded_and_explained(self):
        for plan in [self.plan(model="older"), self.plan(catalog=None)]:
            self.assertEqual(plan["settings"]["lead"]["reasoning"], "high")
            self.assertTrue(plan["notices"])
        self.assertEqual(
            self.plan(priority="fast")["settings"]["reader"]["reasoning"], "low"
        )
        self.assertEqual(
            self.plan(priority="balanced")["settings"]["solver"]["reasoning"], "high"
        )
        self.assertEqual(
            self.plan(reasoning="ultra", tokens=65000)["settings"],
            dict(solver=dict(model="primary", reasoning="ultra")),
        )

    def test_long_critique_preserved_and_repriced(self):
        plan = self.plan()
        observed = {}
        detail = "Unusual regime.\n" + "Проверка. " * 500

        def respond(req, timeout):
            observed[req["role"]] = (timeout, req["packet"])
            reply, cost = record(req, timeout)
            if req["role"] == "critic":
                reply["evidence"] = detail
            return reply, cost

        result = team.execute(plan, self.root, runner=respond)
        self.assertEqual(result["state"], "complete")
        self.assertEqual(
            observed["lead"][1]["unverified_proposals"]["critic"]["evidence"], detail
        )
        self.assertGreater(observed["lead"][0], observed["reader"][0])
        unlimited = team.pending_costs(plan, {"critic": {"evidence": detail}})
        self.assertGreater(unlimited["lead"], plan["allowances"]["lead"])

    def test_reprice_before_review(self):
        def large(req, timeout):
            answer, cost = record(req, timeout)
            answer["evidence"] = "a" * 220000
            return answer, cost

        run = team.execute(self.plan(), self.root, runner=large)
        self.assertEqual(run["state"], "paused")
        self.assertEqual(list(run["history"]), ["solver"])
        self.assertGreater(run["needed"], run["remaining"])

    def test_worker_lost_after_provider_receipt(self):
        plan = self.plan()
        saved = {}

        def lost(req, timeout):
            answer, cost = record(req, timeout)
            saved.update(
                request=team.meter.digest(req),
                answer=answer,
                usage=cost["usage"][0],
                seconds=0.1,
            )
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            team.execute(plan, self.root, runner=lost)
        self.assertEqual(team.execute(plan, self.root, runner=None)["state"], "paused")
        for fake in (
            saved | dict(request="wrong"),
            saved | dict(usage={}),
            saved | dict(answer={}),
        ):
            with self.assertRaises((ValueError, KeyError)):
                team.recover(plan, self.root, fake)
        after = team.recover(plan, self.root, saved)
        self.assertEqual(after["state"], "ready")
        self.assertEqual(
            after["history"]["solver"]["source"], "operator_recovered_receipt"
        )
        with self.assertRaises(ValueError):
            team.recover(plan, self.root, saved)
        seen = []

        def resume(req, timeout):
            seen.append(req["role"])
            return record(req, timeout)

        result = team.execute(plan, self.root, runner=resume)
        self.assertNotIn("solver", seen)
        self.assertEqual(result["known_tokens"], 3500)

    def test_real_process_timeout_and_disagreement(self):
        import subprocess
        import sys

        plan = self.plan()
        saved = {}

        def work(req, timeout):
            answer, cost = record(req, timeout)
            if req["role"] == "solver":
                answer["decision"] = "keep the current features"
            if req["role"] == "specialist":
                answer["decision"] = "replace the current features"
                saved.update(
                    request=team.meter.digest(req),
                    answer=answer,
                    usage=cost["usage"][0],
                    seconds=0.1,
                )
                subprocess.run(
                    [sys.executable, "-c", "import time;time.sleep(10)"],
                    timeout=0.05,
                    check=True,
                )
            return answer, cost

        state = team.execute(plan, self.root, runner=work)
        self.assertEqual(state["known_tokens"], 700)
        self.assertIsNone(state["remaining"])
        self.assertTrue((self.root / "specialist.json").is_file())
        self.assertEqual(
            team.parse(self.root / "specialist.json")["error"], "TimeoutExpired"
        )
        team.recover(plan, self.root, saved)
        reviewed = []

        def resume(req, timeout):
            answer, cost = record(req, timeout)
            if req["role"] in ("critic", "lead"):
                sources = req["packet"]["unverified_proposals"]
                reviewed.append(
                    (
                        req["role"],
                        sources["solver"]["decision"],
                        sources["specialist"]["decision"],
                    )
                )
                answer["decision"] = "abstain"
            return answer, cost

        result = team.execute(plan, self.root, runner=resume)
        self.assertEqual(
            reviewed,
            [
                (r, "keep the current features", "replace the current features")
                for r in ("critic", "lead")
            ],
        )
        self.assertEqual(result["advice"]["decision"], "abstain")
        self.assertEqual(result["known_tokens"], 3500)
        self.assertFalse((self.root / "audit.json").exists())
        self.assertEqual(result, team.execute(plan, self.root, runner=None))


class PanelTests(unittest.TestCase):
    def test_preserve_complete_control_and_defer_infeasible_branch(self):
        from examples.research import rolling_quotes as task

        state = SimpleNamespace(completed={}, left=100)
        state.remaining = lambda: state.left
        durations = {task.CONTROL: 2, "extra-joint-14": 20, "boost-joint-28": 3}
        calls = []

        def fit(run, days, arm, cut):
            key = f"{arm}/{cut}"
            if key not in run.completed:
                calls.append(arm)
                run.left -= durations[arm]
                run.completed[key + "/block-0"] = dict(
                    value=dict(seconds=durations[arm])
                )
                run.completed[key] = dict(value=dict(mse=1 / durations[arm]))
            return run.completed[key]["value"]

        with patch.object(task, "BLOCKS", dict(boost=1, extra=1)), patch.object(
            task, "fit", side_effect=fit
        ), contextlib.redirect_stdout(StringIO()):
            order = task.compare(state, None, list(durations))
            self.assertEqual(order, ["boost-joint-28", task.CONTROL])
            self.assertEqual(calls[:8], [task.CONTROL] * 8)
            self.assertEqual(calls.count("extra-joint-14"), 2)
            self.assertEqual(task.panel_seconds(state, "extra-joint-14"), 120)
            self.assertEqual(task.panel_seconds(state, "boost-joint-28"), 0)
            state.completed["extra-joint-14/27/block-0"] = dict(value=dict(seconds=19))
            self.assertEqual(task.panel_seconds(state, "extra-joint-14"), 100)
