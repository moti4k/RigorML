"""Calendar limits, withheld-label exchange and anti-repetition checks."""

import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from scipy import sparse
import pandas as pd

from ml_system.arena import budget, expansion
from ml_system.auto import autopilot as ap, project, handoff
from ml_system.studio import study
from importlib.util import find_spec
from benchmarks.system.auto.long_search.run import data


class LongStudy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.root = home / "study"
        self.cfg = home / "card.json"
        self.path = home / "input.csv"
        x, self.card = data("wine", 20)
        self.card["seconds"] = budget.duration("30d")
        x.to_csv(self.path, index=False)
        self.cfg.write_text(json.dumps(self.card))
        self.args = SimpleNamespace(
            data=self.path,
            card=self.cfg,
            effort="auto",
            wall_seconds=budget.duration("1w"),
            reserve=3600,
            public_topic=None,
            native_trials=1,
            native_time=3600,
        )

    def test_calendar_and_failures(self):
        self.assertEqual(
            [budget.duration(t) for t in ("3d", "1w", "30d", "60", "30m", "4h")],
            [259200, 604800, 2592000, 60, 1800, 14400],
        )
        for t in [
            "-3",
            "0",
            "24hours",
            "1.5d",
            "1y",
            "3days",
            "1000000000000000000000w",
        ]:
            with self.assertRaises(ValueError):
                budget.duration(t)
        for t, n in [
            (float("inf"), 5),
            (float("nan"), 1),
            (True, 1),
            (60, True),
            (60, -1),
            (0, 0),
        ]:
            self.assertFalse(budget.valid_limits(t, n))
        project.plan(self.card, effort="quality")
        for mode, slots in [("fast", 0), ("card", 0), ("quality", 8)]:
            plan = budget.allocation(self.card, "adaptive", mode)
            self.assertEqual(plan["expansion"], slots)
            self.assertEqual(
                plan["ordinary"] + slots + plan["quality_trials"], plan["proposals"]
            )
        self.args.reserve = self.args.wall_seconds
        with self.assertRaises(ValueError):
            ap.initialize(self.args, self.root)
        self.args.reserve = 3600
        self.args.native_trials = 21
        with self.assertRaises(ValueError):
            ap.initialize(self.args, self.root)

    @unittest.skipUnless(find_spec("psutil"), "Optional Studio runtime")
    def test_month_studio_queue(self):
        from ml_system.studio import runtime

        home = runtime.dbdir(self.root)
        key = runtime.register(
            home,
            "long",
            runtime.request(1, 1),
            automatic=True,
            csv=self.path,
            card=self.cfg,
            hold=True,
            effort="quality",
        )
        self.assertTrue(key)

    def test_fold_local_geometry(self):
        x = np.arange(80, dtype=float).reshape((20, 4))
        for family in expansion.MECHANISMS:

            def get(z):
                return expansion.features(
                    sparse.csr_matrix(z), np.arange(10), f"geometry:{family}:8", 33
                ).toarray()

            a = get(x)
            other = x.copy()
            other[10:] *= -999
            np.testing.assert_allclose(a[:10], get(other)[:10])
            self.assertEqual(a.shape, (20, 12))

    def test_rotation(self):
        pool = {"A": [1], "B": [1], "C": [1]}
        records = []
        for family in pool:
            self.assertEqual(expansion.next_family(pool, records), family)
            records.append(dict(family=family, gain=2 if family == "C" else 0))
        records.append(dict(family="C", gain=0))
        self.assertNotEqual(expansion.next_family(pool, records), "C")
        records[-1]["gain"] = 1
        self.assertNotEqual(expansion.next_family(pool, records), "C")
        self.assertIsNone(expansion.next_family({"A": []}, records))

    @unittest.skipUnless(os.name == "posix", "POSIX supervisor")
    def test_review_and_one_locked_batch(self):
        self.args.native_trials = 20
        ap.initialize(self.args, self.root)
        with ap.writer(self.root) as lock:
            ap.execute(self.root, lock)
            ap.execute(self.root, lock)
            self.assertEqual(ap.snapshot(self.root)["status"], "review")
            s = ap.read(self.root / "status.json")
            job = ap.check(self.root, s)
            self.assertNotIn("audit", s["completed"])
            self.assertNotIn("search", s["completed"])
            exchange = self.root / s["exchange"]
            query = pd.read_csv(exchange / "query.csv")
            self.assertNotIn("target", query)
            self.assertIn("target", pd.read_csv(exchange / "fit.csv"))
            csv = self.root.parent / "external.csv"
            pred = query[["token"]].copy()
            pred[["p0", "p1", "p2"]] = 1 / 3
            pred.to_csv(csv, index=False)
            entries = [("nullModel", __file__, csv)]
            with patch.object(time, "time", return_value=job["deadline"] - 60):
                self.assertEqual(ap.snapshot(self.root)["fit_remaining"], 0)
                with self.assertRaises(ValueError):
                    handoff.pin(self.root, job, s, entries)
            handoff.pin(self.root, job, s, entries)
            # A kill between the rename and status update must restore the same batch.
            restored = ap.read(self.root / "status.json")
            ap.check(self.root, restored)
            self.assertEqual(restored["native"], s["native"])
            s["review_ended"] = time.time()
            ap.store(self.root, s)
            with self.assertRaises(ValueError):
                handoff.pin(self.root, job, s, entries)
            ap.execute(self.root, lock, finish=True)
            ap.execute(self.root, lock, finish=True)
        s = ap.snapshot(self.root)
        self.assertEqual(s["status"], "complete")
        self.assertEqual(s["native"]["selected"], "incumbent")
        self.assertEqual(study.projection(self.root)["score"], s["final"]["score"])
        self.assertEqual(len([a for a in s["attempts"] if a["stage"] == "audit"]), 1)
        self.cfg.write_text("{}")
        with self.assertRaises(ValueError):
            ap.check(self.root, s)
