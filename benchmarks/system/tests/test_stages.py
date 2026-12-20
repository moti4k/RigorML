import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_system.auto import stages


@unittest.skipUnless(os.name == "posix", "POSIX checkpoint writes")
class StageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "run"
        self.spec = dict(data="fixed")
        self.start = stages.initialize(
            self.root, design=self.spec, seconds=120, reserve=30
        )

    def lock(self, **kwargs):
        return stages.writer(self.root, self.start, design=self.spec, **kwargs)

    def test_accelerated_failure_calendar(self):
        from benchmarks.system.auto.decisions.recovery import simulate

        for n in (7, 30):
            drill = simulate(n)
            self.assertEqual(drill["actual_child_exit"], 47)
            self.assertEqual(drill["baseline_invocations"], 1)
            self.assertEqual(drill["result"]["committed"], n + 3)
            self.assertEqual(drill["result"]["pending_seconds"], 0)

    def test_interruption_and_replay(self):
        with self.lock() as r:
            r.step("first", lambda: ({"score": 0.1}, b"first"))
            head = r.head
            with self.assertRaises(ValueError):
                with self.lock():
                    self.fail("Duplicate process")
            r._append("start", "second", phase="search", until=r.job["until"] - 30)
        with self.lock(prefix=head) as r:
            self.assertEqual(r.events[-1]["type"], "interrupted")
            self.assertEqual(
                r.step("first", lambda: self.fail("duplicate")), {"score": 0.1}
            )
            r.step("second", lambda: (2, b"second"))
            r.step("best", lambda: (1, None), phase="delivery")
            with self.assertRaises(ValueError):
                r.step("again", lambda: (1, None))
            r.step("audit", lambda: (0, None), phase="audit")
            self.assertEqual(r.report()["committed"], 4)
            self.assertEqual(r.report()["phase"], "closed")
            self.assertEqual(len(r.events), 10)
        with self.assertRaises(ValueError):
            stages.Run(self.root, self.start, prefix="stale")
        r.artifact("first").write_bytes(b"edited")
        with self.assertRaises(ValueError):
            stages.Run(self.root, self.start)

    def test_reserve_and_expiry(self):
        with self.lock() as r:
            with patch.object(stages.time, "time", return_value=r.job["until"] - 20):
                with self.assertRaises(TimeoutError):
                    r.step("extra", lambda: self.fail())
                r.step("export", lambda: ("ok", None), phase="delivery")
            with patch.object(stages.time, "time", return_value=r.job["until"] + 1):
                with self.assertRaises(TimeoutError):
                    r.step("grade", lambda: self.fail(), phase="audit")

    def test_failed_delivery_or_grade(self):
        with self.lock() as r:
            with self.assertRaises(RuntimeError):
                r.step(
                    "export",
                    lambda: (_ for _ in ()).throw(RuntimeError()),
                    phase="delivery",
                )
            with self.assertRaises(ValueError):
                r.step("grade", lambda: (0, None), phase="audit")
            r.step("export", lambda: (2, None), phase="delivery")
            with self.assertRaises(ValueError):
                r.step("grade", lambda: (float("nan"), None), phase="audit")
        with self.lock() as r:
            with self.assertRaises(ValueError):
                r.step("other", lambda: (0, None), phase="audit")
            r.step("grade", lambda: (2, None), phase="audit")
        (self.root / "event-00000001.json").unlink()
        with self.assertRaises(ValueError):
            stages.Run(self.root, self.start)

    def test_rolling_trial(self):
        import pandas as pd
        from sklearn.tree import DecisionTreeRegressor
        from examples.research import rolling_quotes as task

        data = self.root.parent / "data"
        data.mkdir()
        for d in pd.date_range("2020-01-01", periods=45):
            s = int(d.value // 10**9)
            pd.DataFrame(
                dict(
                    start=s,
                    ts=[s * 1000 + i for i in [3000, 3500, 4000]],
                    b=[0.2, 0.3, 0.2],
                    a=[0.3, 0.4, 0.3],
                    bs=2,
                    az=1,
                    ad=10,
                    bd=12,
                    asset=1,
                )
            ).to_parquet(data / (d.strftime("%Y%m%d") + ".parquet"))
        config = task.design(data)
        root = self.root.parent / "case"
        pin = stages.initialize(root, design=config, seconds=300, reserve=30)
        with patch.object(
            task, "BLOCKS", dict(boost=1, extra=1, forest=1)
        ), patch.object(
            task,
            "estimate",
            side_effect=lambda *a: DecisionTreeRegressor(random_state=0),
        ), patch.object(
            task.shutil,
            "disk_usage",
            return_value=type("Free", (), {"free": 30 * 2**30}),
        ), contextlib.redirect_stdout(
            io.StringIO()
        ):
            with stages.writer(root, pin, design=config) as r:
                audit = task.execute(r, data)
                self.assertEqual(len(audit["daily"]), 5)
                self.assertEqual(r.phase, "closed")
            with stages.writer(root, pin, design=config) as r:
                self.assertEqual(task.execute(r, data), audit)

    def test_timestamp_boundary(self):
        import numpy as np
        import pandas as pd
        from examples.research.quote_flow import panel

        frame = pd.DataFrame(
            dict(
                start=0,
                ts=[1000, 3000, 3500, 3500, 4000, 4001],
                asset=1,
                b=[0.2, 0.3, 0.4, 0.35, 0.5, 0.45],
                a=[0.3, 0.4, 0.5, 0.45, 0.6, 0.55],
                bs=2,
                az=3,
                bd=4,
                ad=5,
            )
        )
        x, y, t, delta = panel(frame)
        self.assertEqual(t.tolist(), [3000, 4000, 4001])
        self.assertEqual(delta.tolist(), [1000, 1, 0])
        np.testing.assert_allclose(y, [20, -5, 0])
        np.testing.assert_array_equal(x[0], panel(frame.iloc[:2])[0][0])
        shifted = frame.assign(start=300, ts=frame.ts + 300000)
        np.testing.assert_array_equal(
            x, panel(pd.concat([frame, shifted]))[0][len(t) :]
        )
