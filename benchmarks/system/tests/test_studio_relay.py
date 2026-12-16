"""Resume after lost remote replies without repeating training or publishing partial reports."""

from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

from ml_system.auto.seal import encode

if find_spec("psutil"):
    from ml_system.studio import relay, runtime as rt


@unittest.skipUnless(find_spec("psutil"), "Studio dependency")
class Handoff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = rt.dbdir(Path(tmp.name) / "queue")
        card = rt.ROOT / "examples/arena/card.json"
        data = home / "original.csv"
        data.write_text("a,b\n1,2")
        self.opts = dict(automatic=True, csv=data, card=card)
        self.key = rt.register(home, "waiting", rt.request(), **self.opts, defer=True)
        self.home = home
        self.ticket = relay.ticket(home, self.key)
        self.host = dict(cores=8, ram=8, available=6, cpu=5, free=32, gpus=[])

    def test_status_payload_round_trip(self):
        import contextlib
        import io
        import json
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        args = SimpleNamespace(
            remote_home=str(self.home),
            peer="lab",
            python="/python",
            checkout="/repo",
            step="status",
            output=None,
            ticket=self.ticket,
        )
        output = io.StringIO()
        with (
            patch.object(
                relay,
                "command",
                return_value=[sys.executable, "-m", "ml_system.studio.relay"],
            ),
            contextlib.redirect_stdout(output),
        ):
            relay.main(args)
        result = json.loads(output.getvalue())
        (record,) = result.pop("exchanges")
        self.assertEqual(result, relay.respond(self.home, self.ticket, "status"))
        self.assertFalse(result["released"])
        self.assertEqual(record["action"], "status")
        self.assertEqual(
            record["sent_bytes"],
            len(encode(dict(action="status", home=str(self.home), ticket=self.ticket))),
        )
        self.assertGreater(record["received_bytes"], 0)
        self.assertGreater(record["elapsed_ms"], 0)

    def test_competing_retries_and_user_hold(self):
        self.assertIsNone(rt.claim(self.home, self.host))

        def release(_):
            return relay.respond(self.home, self.ticket, "release")

        with ThreadPoolExecutor(max_workers=3) as pool:
            self.assertTrue(all(r["released"] for r in pool.map(release, range(6))))
        rt.arrange(self.home, self.key, "hold")
        self.assertTrue(release(None)["held"])
        self.assertIsNone(rt.claim(self.home, self.host))
        rt.arrange(self.home, self.key, "release")
        self.assertEqual(rt.claim(self.home, self.host), self.key)
        self.assertEqual(release(None)["status"], "running")
        with rt.connect(self.home) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 1)
        self.assertIsNone(rt.claim(self.home, self.host))
        with self.assertRaises(ValueError):
            relay.respond(self.home, self.ticket, "collect")

    def test_no_access_to_unregistered_jobs_or_unknown_targets(self):
        k = rt.register(self.home, "other", rt.request(), **self.opts)
        with self.assertRaises(ValueError):
            relay.ticket(self.home, k)
        with self.assertRaises(ValueError):
            relay.respond(self.home, self.key + "." + "0" * 64, "release")
        for peer in ("-t", "host;echo", "@target", "host:22", "with space"):
            with self.assertRaises(ValueError):
                relay.command(peer, "/app", "/python")
        with self.assertRaises(ValueError):
            rt.register(self.home, "plain", rt.request(), defer=True)
        self.assertIn("StrictHostKeyChecking=yes", relay.command("me@trusted", "/app", "/python"))
        rt.arrange(self.home, self.key, "release")
        rt.arrange(self.home, self.key, "hold")
        self.assertTrue(relay.respond(self.home, self.ticket, "release")["held"])

    def test_tamper_and_repeated_collection(self):
        run = self.home / self.key / "run"
        run.mkdir()
        h = lambda b: sha256(b).hexdigest()
        choice = encode(dict(data=h(self.opts["csv"].read_bytes())))
        report = "Verification\n".encode()
        summary = encode(dict(receipt=h(choice)))
        stamp = encode({"receipt": h(choice), "report.md": h(report), "summary.json": h(summary)})
        for k, b in zip(relay.FILES, [stamp, choice, report, summary], strict=True):
            (run / k).write_bytes(b)
        rt.update(self.home, self.key, status="done")
        fetch = lambda: relay.respond(self.home, self.ticket, "collect")
        out = self.home / "saved"
        for _ in range(2):
            self.assertEqual(relay.receive(fetch(), self.ticket, "collect", out)["receipt"], h(choice))
        (out / "report.md").write_text("local user edits")
        with self.assertRaises(ValueError):
            relay.receive(fetch(), self.ticket, "collect", out)
        self.assertEqual((out / "report.md").read_text(), "local user edits")
        (run / "summary.json").write_text("{}")
        with self.assertRaises(ValueError):
            fetch()
