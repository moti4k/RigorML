"""Contract checks and a real offline run with a held group split."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from ml_system.auto import autopilot as ap
from ml_system.studio import study
from ml_system.auto.autowork import depth


class Routing(unittest.TestCase):
    def test_quality_reserves_room_and_responds_to_fold_disagreement(self):
        card = dict(trials=5, domain="table")
        job = dict(effort="auto")
        for trials, uncertain, seconds, expected in [
            (3, True, 60, "card"),
            (5, True, 60, "quality"),
            (5, False, 60, "card"),
            (6, False, 60, "quality"),
            (6, True, 2, "card"),
        ]:
            with self.subTest(trials=trials, time=seconds, uncertain=uncertain):
                mode, _ = depth(
                    job,
                    dict(card, trials=trials),
                    dict(fold_disagreement=uncertain),
                    seconds,
                    1,
                )
                self.assertEqual(mode, expected)

    def test_pick_uses_development_only_and_detects_a_changed_reference(self):
        c = dict(selected="boost", check=0.7, starter_signature="same")
        t = dict(
            selected="winner",
            check=0.8,
            starter="boost",
            starter_score=0.7,
            starter_signature="same",
        )
        s = dict(completed={"control": {}, "search": {}, "audit": {}})

        def choose(metric):
            with patch.object(
                ap, "action", side_effect=lambda r, s, k: {"control": c, "search": t}[k]
            ):
                return ap.select(None, s, dict(contract=dict(metric=metric)))["stage"]

        self.assertEqual(choose("accuracy"), "search")
        self.assertEqual(choose("ndcg10"), "search")
        self.assertEqual(choose("log_loss"), "control")
        t["check"] = 0.7
        self.assertEqual(choose("accuracy"), "control")
        t.update(check=0.6, starter_signature="other")
        self.assertEqual(choose("log_loss"), "control")

    def test_aborted_attempts_charge_the_training_budget(self):
        s = dict(search_seconds=0)
        for stage in ap.STAGES:
            ap.charge(s, dict(stage=stage, started=1), 3, "interrupted")
        self.assertEqual(s["search_seconds"], 4)

    def test_only_the_supplied_public_topic_is_queried(self):
        from ml_system.auto import inquiry

        with (
            patch.object(
                inquiry.literature, "discover", side_effect=TimeoutError
            ) as papers,
            patch.object(
                inquiry, "_repositories", return_value=dict(results=[])
            ) as code,
        ):
            results = inquiry.lookup("forest calibration")
        self.assertEqual(results["crossref"]["status"], "unavailable")
        self.assertEqual(results["github"]["status"], "empty")
        for fn in (papers, code):
            fn.assert_called_once_with("forest calibration", 5)


@unittest.skipUnless(os.name in ("posix", "nt"), "Local supervisor")
class Supervision(unittest.TestCase):
    def setUp(self):
        from examples.arena.make import example

        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        home = Path(t.name)
        self.root = home / "study"
        self.data = home / "train.csv"
        example().iloc[:-80].to_csv(self.data, index=False)
        self.a = SimpleNamespace(
            data=self.data,
            card=Path(__file__).resolve().parents[3] / "examples/arena/card.json",
            effort="card",
            wall_seconds=240,
            public_topic=None,
        )

    def test_linked_project_can_start_and_replay_from_its_own_directory(self):
        # Exercise the actual Codex install path without an editable install or PYTHONPATH.
        here = self.root.parent
        name = "first study"
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        # A Windows checkout may be on a volume without symlink privileges.
        entry = ap.CHECKOUT / "rigorml.py"
        if os.name != "nt":
            subprocess.run(
                [sys.executable, "-m", "rigorml", "codex", "--project", here],
                cwd=ap.CHECKOUT,
                env=env,
                check=True,
                capture_output=True,
            )
            entry = Path(".agents/skills/using-rigorml/run.py")
        (here / "card.json").write_bytes(self.a.card.read_bytes())
        (here / "ml_system.py").write_text(
            "raise AssertionError('project file imported')"
        )
        original = self.data.read_bytes()

        def call(*args):
            result = subprocess.check_output(
                [sys.executable, str(entry), "auto", *args],
                cwd=here,
                env=env,
                text=True,
                timeout=100,
            )
            return json.loads(result)

        launch = call(
            "unattended",
            "start",
            name,
            self.data.name,
            "card.json",
            "--wall-seconds",
            "120",
            "--background",
        )
        deadline = time.monotonic() + 130
        while True:
            status = ap.snapshot(here / name)
            if not status["active"]:
                break
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.25)
        state = call("unattended", "status", name)
        self.assertEqual(state["request"], launch["request"])
        self.assertEqual(state["status"], "complete", state)
        out = Path(name) / Path(state["report"]).parent
        self.assertTrue((here / out / "report.md").is_file())
        replay = call(
            "verify",
            out / "run",
            self.data.name,
            out / "card.json",
            "--expect",
            state["final"]["receipt"],
        )
        self.assertEqual(replay["score"], state["final"]["score"])
        self.assertEqual(original, self.data.read_bytes())

    def test_reject_invalid_public_topic_before_start(self):
        self.a.public_topic = "https://private.example/item"
        with self.assertRaisesRegex(ValueError, "public"):
            ap.initialize(self.a, self.root)
        self.assertFalse(self.root.exists())

    def test_overdue_resume_cannot_restart_a_clock(self):
        ap.initialize(self.a, self.root)
        with (
            ap.writer(self.root) as lock,
            patch.object(
                ap.time, "time", return_value=ap.snapshot(self.root)["deadline"] + 2
            ),
            patch.object(ap, "run_stage") as run,
        ):
            with self.assertRaisesRegex(ValueError, "out-of-time"):
                ap.supervise(self.root, lock)
            run.assert_not_called()

    def check_studio(self, state):
        view = study.snapshot(self.root)
        self.assertNotIn(str(self.root.parent), json.dumps(view))
        self.assertNotIn("title", view)
        self.assertEqual(view["score"], state["final"]["score"])
        self.assertEqual(view["report"], state["final"]["report_sha256"])
        self.assertEqual(view["receipt"], state["decision"]["receipt"])
        self.assertIn("title", study.snapshot(self.root, self.a.card))
        self.assertEqual(study.snapshot(self.root, self.data), {"error": True})
        with self.assertRaises(ValueError):
            study.measure(self.root, self.data, "0" * 64)
        profile = study.measure(self.root, self.data, view["receipt"])
        self.assertGreater(profile["rows"], 0)
        self.assertEqual(study.snapshot(self.root)["profile"]["rows"], profile["rows"])
        path = self.root / "studio-profile.json"
        wrapper = json.loads(path.read_bytes())
        wrapper["profile"]["rows"] += 1
        path.write_text(json.dumps(wrapper))
        self.assertEqual(study.snapshot(self.root)["profile"], {"error": True})
        path.unlink()
        self.assertEqual(study.snapshot(self.root), view)

    def test_run_stop_resume_and_reject_edits(self):
        root = self.root
        ap.initialize(self.a, root)
        with ap.writer(root) as lock:
            with self.assertRaisesRegex(ValueError, "active"):
                ap.writer(root)
            (root / "STOP").touch()
            ap.supervise(root, lock)
            self.assertEqual(ap.snapshot(root)["status"], "stopped")
            waiting = study.snapshot(root)
            self.assertEqual(waiting["status"], "stopped")
            self.assertNotIn("score", waiting)
            (root / "STOP").unlink()
            ap.supervise(root, lock)
            s = ap.read(root / "status.json")
            self.assertEqual(s["status"], "complete")
            self.assertEqual(
                set(s["completed"]), {"control", "research", "search", "audit"}
            )
            self.assertTrue((root / s["report"]).is_file())
            self.assertEqual(s["decision"]["receipt"], s["final"]["receipt"])
            self.assertEqual(s["decision"], ap.read(root / "decision.json"))
            self.assertEqual(len(list(root.glob("*/run/arena/audit.json"))), 1)
            ap.supervise(root, lock)
            self.assertEqual(s, ap.read(root / "status.json"))
            self.check_studio(s)
            original = self.data.read_bytes()
            self.data.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "Inputs"):
                ap.check(root, s)
            self.data.write_bytes(original)
            (root / "decision.json").write_text(
                json.dumps(dict(s["decision"], check=-1))
            )
            self.assertEqual(study.snapshot(root), {"error": True})
            with self.assertRaisesRegex(ValueError, "decision"):
                ap.check(root, s)
            (root / "decision.json").write_text(json.dumps(s["decision"]))
            (root / s["report"]).write_text("edited")
            with self.assertRaisesRegex(ValueError, "output"):
                ap.check(root, s)
