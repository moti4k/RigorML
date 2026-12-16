"""A release check must inspect the evidence attached to the actual decision."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ml_system.auto import tracker
from ml_system.auto.evidence_audit import audit


class EvidenceAudit(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "plan"
        self.artifact = self.root.parent / "private-file"
        self.artifact.write_bytes(b"first")
        self.start = tracker.init(self.root, [dict(id="run", area="test", check="private task")])
        self.head = self.start["receipt"]

    def trial(self, version="secret-version"):
        self.head = tracker.attempt(
            self.root, self.head, "run", "passed", "private note", version=version,
            minutes=1, files=[self.artifact],
        )["receipt"]

    def test_require_complete_and_anchor(self):
        self.assertTrue(audit(self.root, self.head)["ok"])
        self.assertFalse(audit(self.root, self.head, require_complete=True)["ok"])
        with self.assertRaises(ValueError):
            audit(self.root, None)
        self.trial()
        with self.assertRaises(ValueError):
            audit(self.root, self.start["receipt"])

    def test_new_manual_verdict_does_not_inherit_the_last_trial_version(self):
        self.trial()
        self.artifact.write_bytes(b"replaced")
        self.head = tracker.record(
            self.root, self.head, "run", "passed", "manual review", [self.artifact]
        )["receipt"]
        current = audit(self.root, self.head)
        self.assertEqual(current["versions_of_passed"], {"missing": 1})
        self.assertTrue(current["ok"])
        with patch("ml_system.auto.evidence_audit.sha", wraps=tracker.sha) as read:
            all_events = audit(self.root, self.head, history=True)
            self.assertEqual(read.call_count, 1)
        self.assertFalse(all_events["ok"])
        self.assertEqual(all_events["broken"], [dict(id="run", event=1, item=1, current=False)])

    def test_command_is_read_only_and_hides_private_fields(self):
        self.trial()
        path = self.root.parent / "anchor"
        path.write_text(self.head)
        cmd = [sys.executable, "-m", "rigorml", "auto", "track", "audit", str(self.root),
               "--head-file", str(path), "--require-complete"]
        for code in (0, 1):
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, code, proc.stderr)
            self.assertNotIn("private", proc.stdout)
            self.assertNotIn("secret", proc.stdout)
            self.assertEqual(json.loads(proc.stdout)["ok"], code == 0)
            self.assertFalse((self.root / "overview.json").exists())
            self.assertEqual(path.read_text(), self.head)
            self.artifact.unlink(missing_ok=True)

    @unittest.skipUnless(shutil.which("git"), "Needs a local Git executable")
    def test_pinned_commits_and_wrong_tree(self):
        local = self.root.parent
        def run(*cmd):
            return subprocess.check_output(
                ["git", "-c", "user.name=Test", "-c", "user.email=local@example.invalid",
                 "-c", "commit.gpgsign=false", *cmd], cwd=local, text=True,
            ).strip()
        run("init", "-q")
        run("commit", "--allow-empty", "-qm", "base")
        base = run("rev-parse", "HEAD")
        run("commit", "--allow-empty", "-qm", "tip")
        tip = run("rev-parse", "HEAD")
        from contextlib import chdir
        with chdir(local):
            self.trial(base[:9])
            self.assertTrue(audit(self.root, self.head, commit=tip)["ok"])
            self.trial(tip)
            r = audit(self.root, self.head, commit=base)
            self.assertFalse(r["ok"])
            self.assertEqual(r["versions_of_passed"], {"not_ancestor": 1})
            self.trial("archive-v1")
            self.assertFalse(audit(self.root, self.head, commit=tip)["ok"])
            with self.assertRaises(ValueError):
                audit(self.root, self.head, commit="HEAD")
