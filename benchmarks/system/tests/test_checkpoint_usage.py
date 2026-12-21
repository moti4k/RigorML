"""One accounting destination for restarts, migrations and out-of-order receipts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest

from ml_system.auto import stages, usage


@unittest.skipUnless(os.name == "posix", "POSIX checkpoint writes")
class UsageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "job"
        self.ledger = self.root.parent / "receiver.db"
        self.design = {"seed": 1}
        self.pin = stages.initialize(self.root, design=self.design, seconds=100, reserve=20)

    def sync(self, path=None, **kw):
        return usage.reconcile(path or self.root, self.pin, self.ledger, **kw)["usage"]

    def write(self, path=None):
        return stages.writer(path or self.root, self.pin, design=self.design)

    def test_interruption_failures_and_lost_ack(self):
        with self.write() as run:
            run.step("first", lambda: (1, b"x"))
            run._append("start", "fit", phase="search", until=run.job["until"] - 20)
        a = self.sync()
        self.assertEqual((a["new_attempts"], a["new_completed"]), (1, 1))
        self.assertEqual(self.sync()["new_attempts"], 0)
        with self.write() as run:
            with self.assertRaises(ZeroDivisionError):
                run.step("fit", lambda: (1 / 0, None))
            run.step("fit", lambda: (2, None))
            run.step("save", lambda: (True, None), phase="delivery")
        b = self.sync()
        self.assertEqual((b["new_attempts"], b["new_completed"]), (4, 2))
        moved = shutil.copytree(self.root, self.root.parent / "new")
        self.assertEqual(self.sync(moved)["new_completed"], 0)
        with self.write(moved) as run:
            run.step("save", lambda: self.fail("duplicate delivery"), phase="delivery")
            run.step("grade", lambda: (True, None), phase="audit")
        self.assertEqual(self.sync(moved)["new_attempts"], 1)
        self.assertEqual(self.sync(moved)["total_completed"], 4)
        with closing(sqlite3.connect(self.ledger)) as db:
            rows = db.execute(
                "SELECT outcome, SUM(seconds) FROM usage_attempts GROUP BY outcome"
            )
            self.assertEqual(dict(rows), run.report()["attempt_seconds"])
        with self.assertRaisesRegex(ValueError, "Rollback"):
            self.sync()

    def test_concurrent_collectors(self):
        with self.write() as run:
            run.step("one", lambda: (1, None))
        with ThreadPoolExecutor(max_workers=4) as pool:
            summaries = list(pool.map(lambda _: self.sync(), range(8)))
        self.assertEqual(sum(r["new_completed"] for r in summaries), 1)
        self.assertEqual(sum(r["new_attempts"] for r in summaries), 1)
        self.assertTrue(all(r["total_completed"] == 1 for r in summaries))

    def test_fork_and_bad_receipts(self):
        other = shutil.copytree(self.root, self.root.parent / "fork")
        for path, value in [(self.root, 1), (other, 2)]:
            with self.write(path) as run:
                run.step("same", lambda: (value, None))
        self.sync()
        with self.assertRaisesRegex(ValueError, "fork"):
            self.sync(other)
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.sync(prefix="unknown")
        self.assertEqual(self.sync()["new_attempts"], 0)
        with closing(sqlite3.connect(self.ledger)) as db, db:
            db.execute("DELETE FROM usage_attempts")
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.sync()

    def test_rejects_foreign_database_and_modified_checkpoints(self):
        with self.write() as run:
            run.step("one", lambda: (1, b"saved"))
        with self.assertRaisesRegex(ValueError, "outside"):
            usage.reconcile(self.root, self.pin, self.root / "job.json")
        with closing(sqlite3.connect(self.ledger)) as db:
            db.execute("CREATE TABLE unrelated (id INTEGER)")
        original = self.ledger.read_bytes()
        with self.assertRaisesRegex(ValueError, "dedicated"):
            self.sync()
        self.assertEqual(self.ledger.read_bytes(), original)
        run.artifact("one").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.sync()

    def test_refuse_extended_search_deadline(self):
        with self.write() as run:
            with self.assertRaisesRegex(ValueError, "deadline"):
                run._append("start", "fit", phase="search", until=run.job["until"])
        self.assertEqual(self.sync()["total_attempts"], 0)
