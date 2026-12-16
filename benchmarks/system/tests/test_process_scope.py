"""A disposable process tree cannot outlive an explicit study stop."""

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from ml_system.auto import autopilot as ap
from ml_system.studio.study import activity


CHILD = """
import os, subprocess, sys, time
from pathlib import Path
root = Path(sys.argv[1])
if os.name == 'nt':
    from ml_system.auto.windows import wait_for_assignment
    wait_for_assignment(root, time.time()+15)
grandchild = '''import sys, time
from pathlib import Path
root = Path(sys.argv[1])
(root / "ready").touch()
time.sleep(1.5)
(root / "late").touch()
'''
subprocess.Popen([sys.executable, "-c", grandchild, str(root)])
time.sleep(20)
"""


@contextmanager
def process(root, code):
    with ap.writer(root) as lock:
        p = subprocess.Popen(
            [sys.executable, "-c", code, str(root)],
            cwd=ap.CHECKOUT,
            **ap.child_options(lock),
        )
    try:
        yield p
    finally:
        if p.poll() is None:
            p.kill()
        p.wait(timeout=10)


class ProcessScope(unittest.TestCase):
    def test_status_conflict_retries_same_bytes_and_stops(self):
        conflict = PermissionError("open by a reader")
        conflict.winerror = 5
        with tempfile.TemporaryDirectory() as tmp, patch.object(ap.time, "sleep"):
            path = Path(tmp)
            ap.store(path, {"id": 0})
            original = ap.publish

            def check_prior(file, data):
                self.assertEqual(ap.read(file), {"id": 0})
                if write.call_count < 3:
                    raise conflict
                original(file, data)

            with patch.object(ap, "publish", side_effect=check_prior) as write:
                ap.store(path, {"id": 1})
                self.assertEqual(write.call_count, 3)
                self.assertEqual(write.call_args_list[0], write.call_args_list[-1])
            with patch.object(ap, "publish", side_effect=conflict) as write:
                with self.assertRaises(PermissionError):
                    ap.store(path, {"id": 2})
                self.assertEqual(write.call_count, 8)
            with patch.object(ap, "publish", side_effect=PermissionError()) as write:
                with self.assertRaises(PermissionError):
                    ap.store(path, {"id": 3})
                self.assertEqual(write.call_count, 1)
            self.assertEqual(ap.read(path / "status.json"), {"id": 1})

    def test_worker_retains_ownership_then_releases(self):
        with tempfile.TemporaryDirectory(prefix="ML study ") as tmp:
            root = Path(tmp)
            self.assertEqual(activity(root, "running"), "interrupted")
            self.assertFalse((root / ".lock").exists())
            with process(root, "import time; time.sleep(20)"):
                self.assertEqual(activity(root, "running"), "running")
                with self.assertRaisesRegex(ValueError, "active"):
                    ap.writer(root).close()
            self.assertEqual(activity(root, "running"), "interrupted")
            with ap.writer(root):
                self.assertEqual(activity(root, "starting"), "starting")

    def test_stopping_stage_includes_descendants(self):
        with tempfile.TemporaryDirectory(prefix="ML study ") as tmp:
            root = Path(tmp)
            with process(root, CHILD) as p:
                with ap.stage_scope(p, root):
                    until = time.monotonic() + 15
                    while not (root / "ready").exists():
                        self.assertIsNone(p.poll())
                        self.assertLess(time.monotonic(), until)
                        time.sleep(0.03)
                self.assertIsNotNone(p.poll())
            time.sleep(1.8)
            self.assertFalse((root / "late").exists())
            self.assertEqual(activity(root, "running"), "interrupted")

    @unittest.skipUnless(os.name == "nt", "Win32 assignment gate")
    def test_unassigned_worker_never_runs(self):
        with tempfile.TemporaryDirectory(prefix="ML study ") as tmp:
            root = Path(tmp)
            with process(root, CHILD) as p:
                time.sleep(0.75)
                self.assertIsNone(p.poll())
                self.assertFalse((root / "ready").exists())
