"""Focus, protected commitments and deadline stress across independent waves."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import timedelta
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.system.tests.test_allocation import CLOCK, job, plan, result, trial
from benchmarks.system.tests.test_fidelity import race
from ml_system.auto import allocate, brief, launch, tracker


def contract(**kw):
    return (
        plan(
            job("check", 10, upside=3),
            job("fit", 160, branch="check", after_pilot="check", upside=0),
            job("replicate", 40, branch="check", after_pilot="fit", upside=0),
            job("cheaper", 40),
            protected_paths=[["check", "fit", "replicate"]],
        )
        | kw
    )


def step(p, w, seconds=10, status="completed", **kw):
    return allocate.allocate(
        p,
        [],
        now=CLOCK,
        previous=w,
        result=result(w, seconds=seconds, status=status, **kw),
    )


class Protected(unittest.TestCase):
    def test_loss_does_not_break_a_commitment(self):
        p = contract()
        orig = deepcopy(p)
        w = allocate.allocate(p, [], now=CLOCK)
        self.assertEqual(p, orig)
        self.assertEqual((w["planned_seconds"], w["queue"][0]["seconds"]), (210, 10))
        w = step(p, w, 11, "measured", comparison=trial("new-table", 0.9))
        self.assertEqual(w["completed"][0]["outcome"], "loss")
        self.assertEqual([x["id"] for x in w["queue"]], ["fit"])
        w = step(p, w, 130)
        self.assertEqual(w["queue"][0]["id"], "replicate")
        self.assertEqual(w["planned_seconds"], 80)
        w = step(p, w, 36)
        self.assertEqual(w["spent_seconds"], 177)
        self.assertEqual(w["queue"][0]["id"], "cheaper")

    def test_stopped_and_late(self):
        p = contract()
        w = allocate.allocate(p, [], now=CLOCK)
        for status in ("stopped", "failed"):
            after = step(p, w, status=status)
            self.assertEqual(after["skipped"]["fit"], "pilot-incomplete")
            self.assertEqual(after["queue"][0]["id"], "cheaper")
        late = step(p, w, 41)
        self.assertEqual(late["status"], "resolve-required")
        self.assertEqual(late["queue"], [])

    def test_no_fake_start(self):
        for p, why in [
            (contract(active_seconds=269), "delivery-reserve"),
            (contract(branch_caps={"check": 209}), "branch-cap"),
            (
                contract(deadline=(CLOCK + timedelta(seconds=269)).isoformat()),
                "delivery-reserve",
            ),
            (contract(), "host-capacity"),
        ]:
            if why == "host-capacity":
                p["candidates"][2]["threads"] = 16
            w = allocate.allocate(p, [], now=CLOCK)
            self.assertEqual(w["skipped"]["check"], why)
            self.assertEqual(w["queue"][0]["id"], "cheaper")
        p = contract(deadline=(CLOCK + timedelta(seconds=270)).isoformat())
        w = allocate.allocate(p, [], now=CLOCK)
        w["queue"][0]["runner"] = {}
        launch.check(w, "local", CLOCK)
        with self.assertRaises(ValueError):
            launch.check(w, "local", CLOCK + timedelta(seconds=1))

    def test_bad_chain(self):
        for path in (
            ["check"],
            ["fit", "replicate"],
            ["check", "cheaper"],
            ["check", "fit", "fit"],
            ["check", "absent"],
        ):
            p = contract()
            p["protected_paths"] = [path]
            with self.assertRaises(ValueError):
                allocate.allocate(p, [], now=CLOCK)
        p = contract()
        p["candidates"][1]["required"] = True
        with self.assertRaises(ValueError):
            allocate.allocate(p, [], now=CLOCK)

    def test_screen_will_not_revoke(self):
        p = plan(*[job(k, 20, method=k) for k in "abcd"], protected_paths=[["c", "d"]])
        p["candidates"][-1].update(branch="c", after_pilot="c")
        w = allocate.allocate(p, [], now=CLOCK, screen=race())
        self.assertIn("d", w["screen"]["pause"])
        self.assertNotIn("d", w["screen"]["defer_ids"])

    def test_multi_day_and_modes(self):
        p = contract(mode="manual")
        self.assertFalse(allocate.allocate(p, [], now=CLOCK)["queue"])
        p["candidates"][0]["required"] = True
        w = allocate.allocate(p, [], now=CLOCK)
        self.assertEqual(step(p, w)["queue"][0]["id"], "fit")
        self.assertEqual(
            allocate.allocate(contract(mode="fast"), [], now=CLOCK)["queue"][0]["id"],
            "cheaper",
        )
        p = contract(active_seconds=86461)
        p["candidates"][1]["seconds"] = 86351
        self.assertEqual(allocate.allocate(p, [], now=CLOCK)["planned_seconds"], 86401)
        spec = json.loads(Path("examples/allocation/long.json").read_bytes())
        out = allocate.scenarios(spec, [], [1, 6, 24], now=CLOCK)
        self.assertTrue(out["hypothetical"])
        self.assertEqual(
            [x["proposed_seconds"] for x in out["scenarios"]], [1800, 16500, 59700]
        )
        self.assertEqual(spec["active_seconds"], 21600)
        for bad in ([0], [-1], [float("inf")], [float("nan")], []):
            with self.assertRaises(ValueError):
                allocate.scenarios(spec, [], bad)


class Focus(unittest.TestCase):
    def run_brief(self, *args):
        parser = ArgumentParser()
        brief.bind(parser.add_subparsers())
        out = StringIO()
        with redirect_stdout(out):
            brief.main(
                parser.parse_args(["brief", "Predict component lifetime", *args])
            )
        return json.loads(out.getvalue())

    def test_one_task_budget_without_project_or_catalog(self):
        with (
            patch.object(brief.sources, "plan", side_effect=AssertionError),
            patch.object(brief.tracker, "init", side_effect=AssertionError),
        ):
            out = self.run_brief(
                "--focus",
                "--native",
                "--mode",
                "blind",
                "--budget-minutes",
                "90",
                "--metric",
                "Custom censoring score",
                "--probe",
                "Compare factories",
                "--minimum",
                "Two full recovery windows",
            )
        self.assertEqual(out["budget_minutes"], 90)
        self.assertEqual(out["next"], "Compare factories")
        self.assertEqual(out["check"], "Two full recovery windows")
        self.assertIn("Custom censoring score", out["contract"])
        self.assertNotIn("possible_falsifier", out)
        self.assertNotIn("progress", out)

    def test_budget_and_receipt_are_independent(self):
        for val in ("0", "-1"):
            with self.assertRaisesRegex(ValueError, "positive"):
                self.run_brief("--budget-minutes", val)
        with self.assertRaisesRegex(ValueError, "--track"):
            self.run_brief("--head-file", "receipt", "--budget-minutes", "10")
        out = self.run_brief("--budget-minutes", "2880")
        self.assertNotIn("how much active compute", " ".join(out["budget_questions"]))
        self.assertIn("data_review", out)
        with tempfile.TemporaryDirectory() as dest:
            path = Path(dest) / "plan"
            with self.assertRaisesRegex(ValueError, "differs"):
                brief.scaffold(out, path, 2881)
            self.assertFalse(path.exists())
            receipt = Path(dest) / "head"
            out = self.run_brief(
                "--budget-minutes",
                "2880",
                "--track",
                str(path),
                "--head-file",
                str(receipt),
                "--focus",
                "--data",
                "missing",
                "--probe",
                "Compare factories",
            )
            self.assertEqual(out["deferred"]["test"], "Compare factories")
            self.assertEqual(
                out["budget_minutes"], out["progress"]["remaining_minutes"]
            )
            self.assertEqual(receipt.read_text().strip(), out["progress"]["receipt"])

    def test_independent_question_survives_restart(self):
        job = brief.start(
            "Detect objects", "ready", "vision", "blind", native=True, metric="IoU"
        )
        short = brief.focus(job, "Replace the camera background.", "Two held factories")
        self.assertNotIn("channels", short)
        self.assertNotIn("routes", short)
        self.assertIn("independent", short["boundary"])
        self.assertIn("IoU", short["contract"])
        with tempfile.TemporaryDirectory() as dest:
            path = Path(dest) / "plan"
            first = brief.scaffold(job, path, 2880)
            rows, _, _ = tracker.read(path, first["receipt"])
            self.assertIn("Two held factories", rows["trial"]["action"])
            self.assertIn("background", rows["mechanism"]["action"])
            self.assertEqual(first["remaining_minutes"], 2880)

    def test_missing_data_defers_and_preserves_task(self):
        job = brief.start("New idea", "missing", "market", "offline")
        out = brief.focus(job, "Test queue replay")
        self.assertIn("receipt", out["gap"])
        self.assertIn("Test queue", out["deferred"]["test"])
        self.assertIn("local", out["next"])
        self.assertIn("costs", out["contract"])
        with self.assertRaises(ValueError):
            brief.focus(job, None, "Not a test")
