"""Exercise the guarded batch planner without any fixed wall-time thresholds."""

from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

AVAILABLE = find_spec("psutil") is not None
if AVAILABLE:
    from ml_system.studio import pilot
    from benchmarks.system.studio import calibration


@unittest.skipUnless(AVAILABLE, "Install Studio's optional psutil")
class PilotTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.file = Path(temporary.name) / "batch-plan.json"
        env = patch.dict(os.environ, RIGORML_PILOT=str(self.file), RIGORML_RAM_GIB="1")
        env.start()
        self.addCleanup(env.stop)

    def test_quality_first_and_time_feasibility(self):
        rows = [
            dict(batch=1, ram_gib=0.6, seconds=4.0, quality=0.1),
            dict(batch=2, ram_gib=0.5, seconds=3.0, quality=0.11),
            dict(batch=3, ram_gib=1.1, seconds=1.0, quality=0.02),
        ]
        self.assertEqual(pilot.choice(rows, 5, 1, goal="minimize")["batch"], 1)
        for kwargs in (dict(goal="maximize"), dict(goal="minimize", tolerance=0.02), dict(goal="speed")):
            self.assertEqual(pilot.choice(rows, 5, 1, **kwargs)["batch"], 2)
        with self.assertRaises(pilot.BudgetExceeded):
            pilot.choice(rows, 3.2, 1, goal="speed")
        with self.assertRaises(pilot.BudgetExceeded):
            pilot.choice(rows, 20, 0.4, goal="minimize")

    def test_fresh_fit_and_forecast_persisted_before_training(self):
        visits = []

        def factory(batch, probing):
            if not probing:
                snapshot = self.file.read_text()
                self.assertEqual(json.loads(snapshot)["state"], "training")
                self.assertEqual(pilot.public(self.file)["batch"], batch)
            visits.append((batch, probing))
            return lambda epoch: float(batch * 100 + epoch)

        with patch.object(pilot, "rss", return_value=0.3):
            result, report = pilot.fit(
                factory, [8, 4], steps=5, seconds=30, goal="minimize", probe_steps=2
            )
        self.assertEqual(visits, [(4, True), (8, True), (4, False)])
        self.assertEqual(result, 405.0)
        self.assertEqual(report["state"], "done")
        report["note"] = "/private/trainer"
        self.file.write_text(json.dumps(report))
        self.assertEqual(
            set(pilot.public(self.file)),
            {"batch", "seconds", "ram_gib", "pilot_seconds", "actual_seconds", "actual_gib"},
        )
        self.file.write_text("null")
        self.assertIsNone(pilot.public(self.file))

    def test_growth_stops_before_another_step_without_signaling_processes(self):
        observed = [0.25]
        calls = []

        def factory(batch, probing):
            def step(i):
                if not probing:
                    calls.append(i)
                    observed[0] = 1.1
                return float(i)

            return step

        with patch.object(pilot, "rss", side_effect=lambda *a: observed[0]), patch("os.kill") as kill:
            with self.assertRaisesRegex(pilot.BudgetExceeded, "RAM"):
                pilot.fit(factory, [8], steps=6, seconds=20, goal="minimize", ram_gib=5.0)
            kill.assert_not_called()
        self.assertEqual(calls, [1])
        self.assertEqual(json.loads(self.file.read_bytes())["state"], "limit")

    def test_expired_clock_blocks_next_step(self):
        tick = [0.0]

        def factory(batch, probing):
            def step(i):
                tick[0] += 1.0
                return i

            return step

        with (
            patch.object(pilot, "rss", return_value=0.2),
            patch.object(pilot.time, "monotonic", lambda: tick[0]),
        ):
            with self.assertRaisesRegex(pilot.BudgetExceeded, "deadline"):
                pilot.fit(factory, [1, 2], steps=6, seconds=2, goal="maximize")
        self.assertEqual(tick[0], 2.0)

    def test_invalid_budget_data_and_failed_step(self):
        for batches in ([], [True], [8, 8], [-1]):
            with self.assertRaises(ValueError):
                pilot.fit(None, batches, steps=6, seconds=1, goal="speed")
        with patch.object(pilot, "rss", return_value=0.1):
            with self.assertRaisesRegex(ValueError, "finite"):
                pilot.fit(lambda *a: lambda i: float("nan"), [8], steps=5, seconds=5, goal="minimize")
        self.assertEqual(json.loads(self.file.read_bytes())["state"], "failed")

    def test_frozen_examples_retain_regressions_and_forecasts(self):
        folder = Path(calibration.__file__).parent
        for file in ("calibration.json", "quality.json"):
            archive = json.loads((folder / file).read_bytes())
            self.assertEqual(calibration.validate(archive["cases"]), archive["check"])
            self.assertEqual(archive["check"]["covered"], 3)
            if file == "quality.json":
                self.assertEqual(
                    archive["pilot_sha256"], sha256((folder / "archive/pilot-b51ad52.txt").read_bytes()).hexdigest()
                )
            wins = sum(
                item["validation"] < item["alternatives"]["64"]["loss"]
                for item in archive["cases"].values()
            )
            self.assertEqual(wins, 0 if file == "calibration.json" else 2)
