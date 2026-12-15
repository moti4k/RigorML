"""An opt-in recovery session cannot modify unrelated application data."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
import sqlite3

AVAILABLE = find_spec("psutil") is not None
if AVAILABLE:
    from ml_system.studio import recovery, pilot


@unittest.skipUnless(AVAILABLE, "Install Studio's optional psutil")
class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "study"
        self.path = Path(tmp.name) / "fixture"
        self.path.write_bytes(b"keep")
        self.config = dict(seed=5)
        self.files = dict(source=self.path)
        self.key = recovery.register(
            self.root,
            self.config,
            self.files,
            steps=4,
            metric="cost",
            state_bytes=3,
            cache_bytes=4,
        )

    def invoke(self, fn, until=None):
        return recovery.run(
            self.root,
            self.key,
            self.config,
            self.files,
            fn,
            seconds=10,
            ram_gib=10,
            until=until,
        )

    def session(self):
        return recovery.session(self.root, self.key, self.config, self.files)

    def test_abort_resume_clear_and_repeat(self):
        seen = []

        def update(n, state, run):
            self.assertEqual(state, None if n == 1 else bytes([n - 1]))
            run.cache("a", lambda: b"1234")
            if n == 3 and n not in seen:
                seen.append(n)
                raise KeyboardInterrupt
            seen.append(n)
            return bytes([n]), 1 / n

        with self.assertRaises(KeyboardInterrupt):
            self.invoke(update)
        with self.session() as job:
            self.assertEqual(job.read(), (2, b"\x02"))
            self.assertEqual(job.cache("a", None), b"1234")
            job.clear_cache()
            self.assertEqual(job.bytes_used(), 0)
        self.assertEqual(self.invoke(update), self.invoke(update))
        self.assertEqual(seen, [1, 2, 3, 3, 4])
        self.assertEqual(self.path.read_bytes(), b"keep")

    def test_limits_roll_back_uncommitted_work(self):
        self.invoke(lambda *_: (b"ok", 0.5), 1)

        def overflow(n, state, job):
            job.cache("x", lambda: b"1234")
            job.cache("y", lambda: b"5")

        for fn in (overflow, lambda *_: (b"1234", 0.5)):
            with self.assertRaises(pilot.BudgetExceeded):
                self.invoke(fn)
            with self.session() as job:
                self.assertEqual(job.read(), (1, b"ok"))
                self.assertEqual(job.bytes_used(), 0)

    def test_unregistered_changed_busy_corrupt(self):
        self.invoke(lambda *_: (b"ok", 0.5), 1)
        with self.session() as job:
            with self.assertRaises(sqlite3.OperationalError):
                with self.session():
                    self.fail("no second writer")
            job.db.execute("UPDATE latest SET state=?", (b"bad",))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.invoke(None)
        self.path.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "Changed registration"):
            self.invoke(None)
        self.root = self.root.parent / "other"
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.invoke(None)
        self.assertFalse(self.root.exists())
