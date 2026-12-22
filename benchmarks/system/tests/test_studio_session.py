"""Codex launches from an unrelated checkout and a private home on each test."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

from ml_system.studio import session

ROOT = Path(__file__).resolve().parents[3]
HTTP = build_opener(ProxyHandler({}))


class CodexSession(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.cwd = self.base / "new task"
        self.cwd.mkdir()
        self.env = dict(os.environ, HOME=str(self.base), USERPROFILE=str(self.base))
        for key in (
            "CODEX_THREAD_ID",
            "RIGORML_STUDIO",
            "RIGORML_TASK",
            "PYTHONPATH",
            "RIGORML_QUEUE_HOME",
        ):
            self.env.pop(key, None)
        self.entry = ROOT / "skills/using-rigorml/run.py"
        if os.name != "nt":
            self.cli("codex", "--project", str(self.cwd), direct=True)
            self.entry = self.cwd / ".agents/skills/using-rigorml/run.py"
        (self.cwd / "ml_system.py").write_text("raise RuntimeError('shadow')\n")
        self.addCleanup(self.close, self.cwd)

    def cli(self, *args, cwd=None, direct=False, ok=True, **env):
        res = subprocess.run(
            [sys.executable, str(ROOT / "rigorml.py" if direct else self.entry), *args],
            cwd=cwd or self.cwd,
            env=dict(self.env, **env),
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(res.returncode == 0, ok, res.stderr[:500])
        return res

    def close(self, cwd):
        self.cli("session", "close", cwd=cwd)

    def endpoint(self, cwd=None):
        data = json.loads(self.cli("session", "status", cwd=cwd).stdout)
        return data["url"]

    def state(self, url):
        with HTTP.open(url + "api/state", timeout=5) as r:
            return json.load(r)

    def test_simultaneous_launch_reuse_and_resume(self):
        with ThreadPoolExecutor(max_workers=3) as pool:
            links = list(
                pool.map(lambda _: json.loads(self.cli("session", "open").stdout)["url"], range(3))
            )
        url = self.endpoint()
        self.assertEqual(links, [url] * 3)
        self.assertTrue(url.startswith("http://127.0.0.1:"))
        token = "not-for-an-event"
        result = self.cli("auto", "brief", token, "--mode", "blind", "--focus")
        self.assertIsInstance(json.loads(result.stdout), dict)
        self.assertIn(url, result.stderr)
        state = self.state(url)
        self.assertIsNone(state["control"])
        self.assertNotIn(token, json.dumps(state))
        self.assertEqual(state["session"]["events"][0]["command"], "auto brief")
        with self.assertRaises(HTTPError) as err:
            HTTP.open(Request(url + "api/session", data=b"{}"), timeout=4)
        self.assertEqual(err.exception.code, 403)
        self.close(self.cwd)
        self.assertIsNone(self.endpoint())
        next_url = json.loads(self.cli("session", "open", "--lang", "ru").stdout)["url"]
        self.assertTrue(next_url.endswith("?lang=ru"))
        self.assertEqual(self.state(next_url.split("?")[0])["session"]["total"], 1)

    def test_native_stage_and_isolation(self):
        self.cli("auto", "brief", "fit on history", "--focus", RIGORML_STUDIO="off")
        self.assertIsNone(self.endpoint())
        self.cli(
            "session",
            "note",
            "validation",
            "<held out>",
            "--value",
            "nan",
            "--metric",
            "mae",
            ok=False,
        )
        self.cli(
            "session",
            "note",
            "validation",
            "<held out>",
            "--value",
            "1",
            "--metric",
            "mae",
            "--baseline",
            "2",
            ok=False,
        )
        self.cli(
            "session",
            "note",
            "validation",
            "<held out>",
            "--value",
            "1",
            "--metric",
            "mae",
            "--baseline",
            "2",
            "--direction",
            "min",
        )
        first = self.endpoint()
        other = self.base / "second"
        other.mkdir()
        self.addCleanup(self.close, other)
        self.cli(
            "auto",
            "brief",
            "new task",
            "--focus",
            direct=True,
            cwd=other,
            CODEX_THREAD_ID="redacted",
        )
        self.assertNotEqual(first, self.endpoint(other))
        self.assertNotIn("held out", json.dumps(self.state(self.endpoint(other))))
        event = self.state(first)["session"]["events"][0]
        self.assertEqual((event["label"], event["value"]), ("<held out>", 1))
        self.cli("auto", "brief", "test", "--invalid-argument", ok=False)
        self.assertEqual(self.state(first)["session"]["events"][0]["status"], "failed")

    def test_live_review_plan_and_integrity(self):
        report = self.base / "review.json"
        self.cli(
            "auto",
            "continue",
            ".",
            "--goal",
            "score predictions",
            "--save",
            str(report),
            "--track",
            str(self.base / "plan"),
            "--head-file",
            str(self.base / "receipt"),
        )
        url = self.endpoint()
        payload = self.state(url)
        self.assertTrue(payload["plan"]["tasks"])
        self.assertTrue(payload["history"]["receipt"])
        report.write_text("{}")
        self.assertTrue(self.state(url)["history"]["error"])
        self.assertTrue(self.state(url)["plan"]["tasks"])
        self.assertFalse((self.cwd / ".rigorml").exists())

    def test_projection_is_bounded_and_private(self):
        for i in range(session.RECENT + 3):
            session.record(self.base, "research", "note", "done", dict(label=str(i)))
        refs, feed = session.snapshot(self.base)
        self.assertEqual(refs, {})
        self.assertEqual(feed["total"], session.RECENT + 3)
        self.assertEqual(len(feed["events"]), session.RECENT)
        self.assertEqual(feed["events"][0]["label"], str(session.RECENT + 2))

    def test_optional_viewer_does_not_break_work(self):
        if os.name == "nt":
            self.skipTest("POSIX permission bits")
        home = self.base / ".rigorml"
        home.write_text("unavailable")
        result = self.cli("auto", "brief", "score predictions", "--focus")
        self.assertIsInstance(json.loads(result.stdout), dict)
        self.assertIn("Studio unavailable", result.stderr)
        home.unlink()

    def test_follow_counts_without_changing_the_study(self):
        path = self.base / "stats.json"

        def write(paired):
            path.write_text(
                json.dumps(
                    dict(
                        at=1700000000000,
                        summary=dict(
                            planned=10, slots=4, forecasts=3, paired=paired, secret="never sent"
                        ),
                    )
                )
            )

        write(1)
        args = (
            "session",
            "coverage",
            str(path),
            "--label",
            "Validation",
            "--planned",
            "10",
            "--minimum",
            ".90",
        )
        response = json.loads(self.cli(*args).stdout)
        self.assertEqual(response["coverage"]["pending"], 2)
        url = response["url"]
        write(2)
        data = self.state(url)
        self.assertEqual(data["session"]["coverage"]["pending"], 1)
        self.assertNotIn("never sent", json.dumps(data))
        self.assertNotIn(str(path), json.dumps(data))
        self.cli("session", "result", ok=False)
        write(4)
        self.assertEqual(self.state(url)["session"]["coverage"], {"error": True})
        self.cli(*args, ok=False)
        self.cli("session", "coverage", "--clear")
        self.assertNotIn("coverage", self.state(url)["session"])
        self.assertTrue(path.exists())
