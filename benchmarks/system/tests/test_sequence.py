"""Small hostile schedules and restart tests for the on-disk plan."""

from pathlib import Path
import tempfile
from importlib.util import find_spec
import unittest
from unittest.mock import patch

from ml_system.auto import tracker as ledger


class Sessions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "plan"
        self.spec = [dict(id=k, area=k[0], check="measure " + k) for k in ("a1", "a2", "b", "c")]
        self.start = ledger.init(self.root, self.spec)
        self.head = self.start["receipt"]
        self.file = Path(tmp.name) / "secret-path"
        self.file.write_text("data")

    def progress(self, k, outcome="progress"):
        result = ledger.attempt(
            self.root,
            self.head,
            k,
            outcome,
            "private note",
            version="private version",
            minutes=4,
            next_test="test new split",
            files=[self.file],
        )
        self.head = result["receipt"]
        return result

    def change(self, patch):
        out = ledger.revise(self.root, self.head, patch, "new observation")
        self.head = out["receipt"]
        return out

    def test_rotate_deepen_and_resume(self):
        self.assertEqual(self.start["next"], ["a1", "b", "c", "a2"])
        self.assertEqual(self.progress("a1")["reason"], "deepen")
        self.file.write_text("new")
        self.assertEqual(self.progress("a1")["next"][0], "b")
        self.assertEqual(self.progress("b", "flat")["next"][0], "c")
        out = self.progress("c", "flat")
        self.assertEqual(out["next"][0], "a2")
        self.assertEqual(out, ledger.status(self.root, self.head))
        self.assertEqual(out["minutes"], 16)

    def test_deepening_needs_verifiable_new_evidence(self):
        with self.assertRaises(ValueError):
            ledger.attempt(
                self.root, self.head, "b", "progress", "ok", version="v1", minutes=2, next_test="try"
            )
        self.progress("b")
        self.progress("a1", "flat")
        self.file.rename(self.root / "elsewhere")
        self.file = self.root / "elsewhere"
        self.assertNotEqual(self.progress("b")["reason"], "deepen")
        self.assertIn("b", self.progress("b")["reframe"])
        self.assertIn("b", self.change({"actions": {"b": "test new split"}})["reframe"])
        self.assertNotIn("b", self.change({"actions": {"b": "change control"}})["reframe"])

    def test_cycle_and_changed_prerequisite(self):
        self.change({"requires": {"b": ["a1"], "c": ["b"]}})
        with self.assertRaises(ValueError):
            self.change({"requires": {"a1": ["c"]}})
        with self.assertRaises(ValueError):
            self.progress("c", "passed")
        self.progress("a1", "passed")
        original = self.file
        self.file = self.root / "second"
        self.file.write_text("downstream")
        self.progress("b", "passed")
        self.progress("c", "passed")
        original.write_text("changed")
        self.assertEqual(ledger.status(self.root, self.head)["counts"]["stale"], 3)
        out = self.progress("a1", "passed")
        self.assertEqual(out["counts"]["stale"], 2)
        self.assertEqual(out["waiting"], {"c": ["b"]})
        self.assertEqual(self.progress("b", "passed")["counts"]["stale"], 1)

    def test_repeated_administrative_updates_do_not_buy_follow_ups(self):
        for _ in range(3):
            result = ledger.record(self.root, self.head, "a1", "active", "testing")
            self.head = result["receipt"]
        self.assertIn("a1", result["reframe"])
        self.assertNotEqual(result["next"][0], "a1")

    def test_revision_and_unavailable_work(self):
        with self.assertRaises(ValueError):
            self.change({"remove": ["b"]})
        r = self.change({"budget_minutes": 4, "add": [dict(id="new", area="n", check="unusual idea")]})
        self.assertEqual(r["revision"], 2)
        self.assertEqual(self.progress("b", "flat")["reason"], "budget")
        self.assertIsNone(self.progress("a1", "blocked")["handoff"])
        out = self.change({"budget_minutes": 12})
        self.assertNotIn("a1", out["next"])
        self.assertEqual(out["remaining_minutes"], 4)
        self.assertEqual(out["history"][1]["version"], "private version")

    def test_atomic_event_and_studio_fields(self):
        with patch("ml_system.auto.tracker.os.link", side_effect=OSError):
            with self.assertRaises(OSError):
                self.progress("a1")
        self.assertEqual(self.start, ledger.status(self.root, self.head))
        out = self.progress("a1")
        ledger.render(self.root, out)
        summary = (self.root / "overview.json").read_text()
        self.assertNotIn("private", summary)
        self.assertNotIn("secret-path", summary)
        self.assertIn("test new split", summary)
        with self.assertRaisesRegex(ValueError, "Stale"):
            ledger.revise(self.root, self.start["receipt"], {"budget_minutes": 4}, "racing")

    def test_all_stalled_no_unbounded_retry(self):
        for k in ("b", "c", "a1", "a2"):
            for _ in range(2):
                out = self.progress(k, "flat")
        self.assertFalse(out["next"])
        self.assertEqual(out["reason"], "reframe")
        self.assertFalse(out["complete"])
        self.assertEqual(len(out["reframe"]), 4)

    @unittest.skipUnless(find_spec("psutil"), "Optional Studio dependencies")
    def test_goal_resumption_and_privacy(self):
        from ml_system.auto.brief import start, scaffold
        from ml_system.studio.server import plan_snapshot

        root = self.root.parent / "second"
        path = self.root.parent / "receipt"
        job = start("private brief", "missing", "series", "blind")
        first = scaffold(job, root, 20, path)
        head = ledger.head_check(root, path, None)
        self.assertEqual(first["receipt"], head)
        report = ledger.status(root, head)
        self.assertEqual(report["context"]["mode"], "blind")
        self.assertEqual(report["context"]["topic"], "private brief")
        self.assertEqual(report["next"], ["contract"])
        self.assertNotIn("private brief", str(plan_snapshot(root)))
        self.assertIn(
            "without opening", next(t["action"] for t in report["checks"] if t["id"] == "sources")
        )
        with self.assertRaises(ValueError):
            ledger.head_check(root, root / "internal", None, create=True)
        passed = ledger.record(root, head, "contract", "passed", "private note", [self.file])
        self.assertTrue(plan_snapshot(root)["error"])
        ledger.checkpoint(root, passed, path, head)
        self.assertEqual(ledger.head_check(root, path, None), passed["receipt"])
        self.assertEqual(plan_snapshot(root)["focus"], "inputs")
        self.assertNotIn("private note", str(plan_snapshot(root)))
        with self.assertRaises(ValueError):
            ledger.head_check(root, path, head)
        with self.assertRaises(ValueError):
            ledger.revise(
                root, passed["receipt"], {"context": dict(report["context"], mode="open")}, "change"
            )

    def test_thirty_six_cycles_and_six_restarts(self):
        seen = []
        for i in range(36):
            if i % 6 == 0:
                out = ledger.status(self.root, self.head)
            k = out["next"][0]
            seen.append(k)
            self.file = self.root / f"proof{i}.txt"
            self.file.write_text(str(i))
            out = self.progress(k)
        self.assertEqual(set(seen), {"a1", "a2", "b", "c"})
        self.assertTrue(all(len(set(seen[i : i + 3])) > 1 for i in range(34)))
        for i in range(0, 30, 6):
            self.assertEqual({k[0] for k in seen[i : i + 6]}, {"a", "b", "c"})
