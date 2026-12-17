"""Queue order is an experiment policy, never a new time allowance."""

from copy import deepcopy
from datetime import timedelta
import unittest

from benchmarks.system.tests.test_allocation import CLOCK, job, plan, result, trial
from ml_system.auto import allocate


class Intensities(unittest.TestCase):
    def test_orders(self):
        p = plan(
            job("quick", 10),
            job("short", 20, upside=3),
            job("best", 90, upside=5),
            job("pilot", 15, upside=2),
            job("full", 80, branch="pilot", after_pilot="pilot"),
            protected_paths=[["pilot", "full"]],
        )
        original = deepcopy(p)
        report = allocate.compare_modes(p, [], now=CLOCK)
        self.assertEqual(p, original)
        self.assertEqual(report["search_seconds"], 240)
        choices = {row["mode"]: row["queue"][0] for row in report["options"]}
        self.assertEqual(
            choices,
            dict(
                fast="quick",
                balanced="short",
                deep="pilot",
                maximum="best",
                adaptive="best",
            ),
        )
        for mode in choices:
            a = allocate.allocate(dict(p, mode=mode), [], now=CLOCK)
            self.assertLessEqual(a["planned_seconds"], 240)
            self.assertNotIn("full", [j["id"] for j in a["queue"]])

    def test_move_after_evidence(self):
        p = plan(
            job("start", 10, upside=6),
            job("follow", 10, branch="start", after_pilot="start", upside=1),
            job("more", 10, branch="start", after_pilot="follow", upside=20),
            job("alternative", 20, upside=4),
            mode="adaptive",
        )
        wave = allocate.allocate(p, [], now=CLOCK)

        def advance(w, candidate):
            return allocate.allocate(
                p,
                [],
                now=CLOCK,
                previous=w,
                result=result(
                    w,
                    seconds=13,
                    status="measured",
                    comparison=trial("new-table", candidate),
                ),
            )

        self.assertEqual(advance(wave, 0.9)["queue"][0]["id"], "alternative")
        after_win = advance(wave, 0.1)
        self.assertEqual(after_win["queue"][0]["id"], "follow")
        second = advance(after_win, 0.1)
        self.assertEqual(second["queue"][0]["id"], "alternative")
        self.assertEqual(second["spent_seconds"], 26)
        self.assertEqual(second["search_seconds"], 214)

    def test_guarantees_take_priority(self):
        for mode in allocate.INTENSITIES:
            p = plan(
                job("pinned", 100, required=True),
                job("leader", 5, upside=35),
                mode=mode,
                deadline=(CLOCK + timedelta(seconds=180)).isoformat(),
            )
            wave = allocate.allocate(p, [], now=CLOCK)
            self.assertEqual(wave["queue"][0]["id"], "pinned")
            self.assertEqual(wave["search_seconds"], 120)
            late = allocate.allocate(p, [], now=CLOCK + timedelta(seconds=30))
            self.assertFalse(late["queue"])
            self.assertEqual(late["status"], "resolve-required")
