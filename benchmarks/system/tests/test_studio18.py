"""Verify the relationship between the scheduler, reports and web controls."""

from hashlib import sha256
from http.client import HTTPConnection
from importlib.util import find_spec
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from benchmarks.system.studio import budget, preview
from ml_system.studio import insights, schedule

HERE = Path(__file__).resolve().parents[1] / "studio"
PSUTIL = find_spec("psutil") is not None
if PSUTIL:
    from ml_system.studio import runtime as rt, server


class Evidence(unittest.TestCase):
    def test_budget_receipt(self):
        raw = json.loads((HERE / "budget.json").read_bytes())
        panel = budget.report(raw)
        self.assertEqual([x["tested"] for x in panel], [32, 128, 226])
        self.assertEqual([x["wins"] for x in panel], [0, 1, 1])
        self.assertEqual([x["ties"] for x in panel], [18, 17, 17])
        raw["records"][0]["choice"] = "post hoc edit"
        with self.assertRaisesRegex(ValueError, "digest"):
            budget.report(raw)
        raw["records"].pop()
        with self.assertRaisesRegex(ValueError, "panel"):
            budget.report(raw)

    def test_all_window_protocol(self):
        report = preview.studies()["participation"]
        choice = report["choice"]
        self.assertEqual(choice["config"], sha256((HERE / "participation.py").read_bytes()).hexdigest())
        self.assertEqual(choice["inputs"], json.loads((HERE / "partitions.json").read_bytes()))
        self.assertEqual(
            choice["selected"], min(choice["development"], key=lambda k: choice["development"][k]["loss"])
        )
        self.assertEqual(report["counts"], [3151, 7509, 860])
        self.assertEqual(choice["selected"], "boost")
        audit = report["audit"]
        self.assertTrue(
            all(x < y for x, y in zip(audit["persistence"]["days"], audit["boost"]["days"], strict=True))
        )

    @unittest.skipUnless(PSUTIL and find_spec("sklearn"), "Refit dependencies")
    def test_asof_and_label_window(self):
        from benchmarks.system.studio.participation import windows
        import numpy as np

        clock = np.array([100, 1000, 1900])
        times = np.array([10, 40, 41, 999, 1900])
        y = np.array([0, 1, 0, 1, 0])
        a = windows(times, y, clock)
        self.assertEqual(a.target.tolist(), [2, 0, 1])
        self.assertEqual(a.side.tolist(), [1, 0, 1])
        y[2:] = 1 - y[2:]
        b = windows(times, y, clock)
        self.assertTrue(a.drop(columns="target").iloc[0].equals(b.drop(columns="target").iloc[0]))
        with self.assertRaises(ValueError):
            windows(np.array([1, 1]), np.array([0, 1]), clock)

    def test_offline_copy(self):
        html = preview.render()
        self.assertIn("Content-Security-Policy", html)
        self.assertNotIn("script defer src=", html)
        self.assertNotIn('href="/ui.css"', html)
        saved = preview.recording()
        self.assertEqual(
            [j.get("position") for j in saved["jobs"] if j["status"] == "queued"], [1, 2, 3, None]
        )
        self.assertEqual(len(saved["jobs"]), 16)
        with patch.object(preview, "HERE", Path(tempfile.mkdtemp())):
            tmp = preview.HERE
            self.addCleanup(tmp.rmdir)
            self.addCleanup((tmp / "session.json").unlink)
            (tmp / "session.json").write_text(json.dumps(dict(saved, control="live")))
            with self.assertRaises(ValueError):
                preview.recording()

    def test_contingent_advice(self):
        folds = {"a": [0.1, 0.2], "b": [0.2, 0.1]}
        self.assertEqual(insights.suggestions("rmse", "time", folds, []), ["skforecast", "nested-eval"])
        tied = {"a": [0.1, 0.2], "b": [0.2, 0.2]}
        self.assertEqual(insights.suggestions("log_loss", "iid", tied, []), ["temperature-calibration"])
        trials = [dict(stable=False, gain=0.01)] * 2
        self.assertEqual(insights.suggestions("rmse", "iid", {}, trials), ["learning-curves"])
        self.assertEqual(
            insights.suggestions("rmse", "iid", {}, trials + [dict(stable=True, gain=0.1)]), []
        )
        for job in preview.recording()["jobs"]:
            d = job["data"]
            if "tests" in d:
                self.assertEqual(
                    d["suggestions"], insights.suggestions(d["metric"], d["split"], d["folds"], d["tests"])
                )

    def test_comparability_and_direction(self):
        config = dict(domain="table", contract={"metric": "accuracy", "seed": 1})
        src = dict(dataset="hash", config=config, layout={"groups": "A"}, source="hash")
        result = dict(audit={"strong": 0.7, "selected": 0.72}, interval=[0.01, 0.03])
        details = dict(metric="accuracy", unit_slices=[dict(units=12, strong=0.7, selected=0.68)])
        info = insights.summarize(src, result, details)
        self.assertAlmostEqual(info["gain"], 0.02)
        self.assertAlmostEqual(info["slices"][0]["gain"], -0.02)
        self.assertEqual(info["verdict"], "positive")
        for diff in (
            dict(dataset="other"),
            dict(layout={"groups": "B"}),
            dict(source="code"),
            dict(config=dict(config, contract=dict(config["contract"], seed=2))),
        ):
            self.assertNotEqual(
                info["group"], insights.summarize(dict(src, **diff), result, details)["group"]
            )
        loss = insights.summarize(src, result, dict(details, metric="rmse", changed_predictions=False))
        self.assertAlmostEqual(loss["gain"], -0.02)
        self.assertEqual(loss["verdict"], "unchanged")

    def test_score_time_frontier(self):
        data = dict(group="one", metric="log_loss", direction=-1)
        jobs = [
            dict(id=k, status="done", started=1, ended=1 + dt, data=dict(data, audit=dict(selected=v)))
            for k, v, dt in (("fast", 0.4, 1), ("dominated", 0.4, 2), ("best", 0.3, 3))
        ]
        jobs.append(dict(jobs[0], status="failed"))
        (group,) = insights.compare(jobs)
        self.assertEqual(
            [(r["id"], r["efficient"]) for r in group["rows"]],
            [("best", True), ("fast", True), ("dominated", False)],
        )
        self.assertAlmostEqual(group["rows"][-1]["gap"], 0.1)

    def test_interleaved_metrics(self):
        a = insights.custom(
            [[2, "loss", 4, "dev"], [1, "loss", 5, "dev"], [2, "loss", 3, "dev"], [1, "loss", 2, "train"]],
            10,
        )
        self.assertEqual([x["n"] for x in a["series"]], [2, 1])
        self.assertEqual(a["series"][0]["change"], -2)
        self.assertEqual(a["steps"], 10)

    def test_long_memory_trace(self):
        trace = insights.MemoryTrace()
        for i in range(6000):
            trace.add(i / 2, 20 if i == 10 else 0.5)
        points = json.loads(trace.dump())["rss"]
        self.assertLessEqual(len(points), 120)
        self.assertEqual(points, sorted(points))
        self.assertIn([5, 20], points)


@unittest.skipUnless(PSUTIL, "Optional local Studio requirements")
class Dispatch(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.home = rt.dbdir(Path(root.name) / "jobs")
        self.csv = self.home / "private.csv"
        self.csv.write_text("x,y\n1,0\n")
        self.host = dict(cpu=5, cores=12, ram=16, available=12, free=32, gpus=[])

    def add(self, **resources):
        return rt.register(
            self.home,
            "test",
            rt.request(**resources),
            csv=self.csv,
            card=rt.ROOT / "examples/arena/card.json",
        )

    def test_previous_queue(self):
        with sqlite3.connect(self.home / "queue.db") as db:
            db.execute(
                "CREATE TABLE old AS SELECT id,label,kind,status,created,started,ended,owner,born,pid,child_born,note,spec,gpu,peak,cpu,progress FROM jobs"
            )
            db.execute("DROP TABLE jobs")
            db.execute("ALTER TABLE old RENAME TO jobs")
            db.execute("INSERT INTO jobs(id,status) VALUES('keep','done')")
        for _ in range(2):
            rt.dbdir(self.home)
        with rt.connect(self.home) as db:
            self.assertEqual(
                tuple(db.execute("SELECT id,held,priority FROM jobs").fetchone()), ("keep", 0, 0)
            )

    def test_order_and_claim(self):
        blocked, held, first, next_id = self.add(scratch=80), self.add(), self.add(), self.add()
        rt.arrange(self.home, held, "hold")
        rt.arrange(self.home, next_id, "first")
        rt.arrange(self.home, blocked, "first")
        snap = rt.snapshot(self.home, self.host)
        seen = {j["id"]: j for j in snap["jobs"]}
        self.assertNotIn("position", seen[held])
        self.assertEqual(seen[blocked]["shortfall"], 50)
        self.assertEqual(seen[next_id]["position"], 2)
        self.assertEqual(seen[next_id]["dispatch"], 1)
        self.assertEqual(seen[next_id]["reason"], "No worker")
        self.assertNotIn("wait", seen[next_id])
        self.assertEqual(rt.claim(self.home, self.host), next_id)
        with self.assertRaises(ValueError):
            rt.arrange(self.home, next_id, "hold")
        rt.arrange(self.home, held, "release")
        self.assertEqual(
            {j["id"] for j in rt.snapshot(self.home, self.host)["jobs"] if j.get("position")},
            {first, held, blocked},
        )

    def test_eta(self):
        now = 100
        active = dict(kind="arena", status="running", ask=rt.request(), started=90, estimate=20)
        a = dict(kind="arena", status="queued", ask=rt.request(), held=False, estimate=30)
        b = dict(a)
        cfg = rt.settings(self.home)
        schedule.plan(self.host, [active, a, b], cfg, now, rt.admit, True)
        self.assertEqual([a["wait"], b["wait"]], [10, 40])
        for cost in (None, 1):
            c = dict(kind="arena", status="queued", ask=rt.request(), held=False)
            schedule.plan(self.host, [dict(active, estimate=cost), c], cfg, now, rt.admit, True)
            self.assertNotIn("wait", c)
        for live in (time.time(), time.time() - 30):
            with rt.connect(self.home) as db:
                db.execute("INSERT OR REPLACE INTO workers VALUES ('worker',?)", (live,))
            self.assertEqual(rt.snapshot(self.home, self.host)["worker"], live > time.time() - 12)

    def test_no_foreground_control(self):
        with self.assertRaises(ValueError):
            rt.register(self.home, "bad", rt.request(), steps=-1)
        key = rt.register(self.home, "own", rt.request(), steps=10)
        with self.assertRaises(ValueError):
            rt.arrange(self.home, key, "first")
        self.assertNotIn("dispatch", rt.snapshot(self.home, self.host)["jobs"][0])

    def test_browser_actions(self):
        key = self.add()
        with server.make_server(self.home, 0, {}, True) as httpd:
            thread = threading.Thread(target=httpd.serve_forever)
            thread.start()
            try:

                def query(method, path, headers=None):
                    conn = HTTPConnection("127.0.0.1", httpd.server_port, timeout=3)
                    conn.request(method, path, headers=headers or {})
                    response = conn.getresponse()
                    result = response.status, response.read()
                    conn.close()
                    return result

                status, body = query("GET", "/api/state")
                self.assertEqual(status, 200)
                route = f"/api/queue/{key}/hold"
                headers = {
                    "X-Studio-Token": json.loads(body)["control"],
                    "Origin": f"http://127.0.0.1:{httpd.server_port}",
                }
                self.assertEqual(query("POST", route)[0], 403)
                self.assertEqual(query("POST", route, headers)[0], 200)
                self.assertTrue(rt.snapshot(self.home, self.host)["jobs"][0]["held"])
                rt.update(self.home, key, status="done")
                self.assertEqual(query("POST", route, headers)[0], 409)
            finally:
                httpd.shutdown()
                thread.join()
