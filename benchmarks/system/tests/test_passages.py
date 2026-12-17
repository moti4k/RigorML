from contextlib import redirect_stdout, redirect_stderr
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_system import fieldwork, passages


class TestReading(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.study = self.root / "study"
        self.text = self.root / "note"
        self.text.write_text("Trial\nrare outcome across sites\nreplication failed\n")
        self.url = "https://example.org/study"
        fieldwork.start(self.study, fieldwork.plan("transport"))

    def cmd(self, *args):
        buf = StringIO()
        with patch("sys.argv", ["research", *map(str, args)]), redirect_stdout(
            buf
        ), redirect_stderr(StringIO()):
            fieldwork.main()
        return json.loads(buf.getvalue())

    def read(self):
        return self.cmd(
            "inspect",
            self.study,
            self.root / "first",
            "--local",
            self.text,
            "--url",
            self.url,
            "--find",
            "rare outcome",
            "--find",
            "unknown",
        )

    def test_local_and_replay(self):
        with patch.object(passages, "fetch", side_effect=AssertionError):
            a = self.read()
            self.assertEqual(a["results"][0]["passages"][0]["section"], "L2")
            self.assertEqual(a["results"][1]["passages"], [])
            snap = self.root / "first"
            for name in ("document", "passages.json", "receipt.json"):
                saved = (snap / name).read_bytes()
                (snap / name).write_bytes(b"[]")
                with self.assertRaises(SystemExit):
                    self.cmd(
                        "inspect",
                        self.study,
                        self.root / "second",
                        "--replay",
                        snap,
                        a["receipt_sha256"],
                        "--find",
                        "rare",
                    )
                (snap / name).write_bytes(saved)
            b = self.cmd(
                "inspect",
                self.study,
                self.root / "second",
                "--replay",
                snap,
                a["receipt_sha256"],
                "--find",
                "failed",
            )
            self.assertEqual(a["body_sha256"], b["body_sha256"])
            self.assertEqual(a["accessed"], b["accessed"])
            self.assertFalse(b["network"])

    def test_network_boundaries(self):
        with patch.object(passages, "fetch", side_effect=AssertionError):
            for mode in ["blind", "offline"]:
                p = self.root / mode
                fieldwork.start(p, fieldwork.plan("topic", mode=mode))
                with self.assertRaises(SystemExit):
                    self.cmd(
                        "inspect",
                        p,
                        self.root / "first",
                        "--pmc",
                        "PMC12",
                        "--find",
                        "a",
                    )
            with self.assertRaises(SystemExit):
                self.cmd(
                    "inspect",
                    self.root / "blind",
                    self.root / "first",
                    "--local",
                    self.text,
                    "--url",
                    self.url,
                    "--find",
                    "a",
                )
            for src in [
                ["--arxiv", "1234.1234"],
                ["--pmc", "PMC123?q"],
                ["--github", "a/b", "main", "src"],
                ["--github", "a/b", "f" * 40, "../src"],
                ["--local", self.text, "--url", "https://user@example.com/"],
            ]:
                with self.assertRaises(SystemExit):
                    self.cmd(
                        "inspect", self.study, self.root / "first", *src, "--find", "a"
                    )
        for data in [b"", b"\0", b"a" * (passages.MAX_BYTES + 1)]:
            with self.assertRaises(ValueError):
                passages.bounded(BytesIO(data))

    def test_paper(self):
        xml = b'<article><article-id pub-id-type="pmcid">PMC99</article-id><title>Results</title><p>rare <i>signal</i></p><script>noise</script><tr><td>A</td><td>12</td></tr><ref-list><p>noise</p></ref-list></article>'
        with patch.object(passages, "fetch", return_value=xml) as f:
            a = self.cmd(
                "inspect",
                self.study,
                self.root / "paper",
                "--pmc",
                "PMC99",
                "--find",
                "rare private noise",
            )
            self.assertNotIn("private", str(f.call_args))
            self.assertEqual(a["results"][0]["unmatched"], ["noise", "private"])
            self.assertEqual(a["count"], 2)
            self.assertEqual(a["results"][0]["passages"][0]["section"], "Results")
            for src in [["--pmc", "PMC98"], ["--arxiv", "2506.11763v1"]]:
                with self.assertRaises(SystemExit):
                    self.cmd(
                        "inspect", self.study, self.root / "bad", *src, "--find", "a"
                    )

    def test_claim_aliases_and_opposition(self):
        pin = self.read()["receipt_sha256"]

        def add(origin, status, *citation):
            return self.cmd(
                "record",
                self.study,
                "papers",
                status,
                origin,
                "--claim",
                "Transfer",
                "--origin",
                origin,
                "--test",
                "paired test",
                "--limit",
                "sites",
                *citation
            )

        with self.assertRaises(SystemExit):
            add("x", "primary", "--reading", self.root / "first", pin, 0)
        add("paper", "primary", "--reading", self.root / "first", pin, 2)
        add("alias", "primary", "--url", self.url + "#table", "--locator", "Table")
        add(
            "alias",
            "primary",
            "--url",
            "https://example.org/duplicate",
            "--locator",
            "Appendix",
        )
        add(
            "other",
            "counter",
            "--url",
            "https://example.org/counter",
            "--locator",
            "Table",
        )
        lead = add(
            "rumour", "lead", "--url", "https://example.org/chat", "--locator", "post"
        )
        c = self.cmd("weigh", self.study, "--expect", lead["digest"])["claims"][0]
        self.assertEqual(c["state"], "conflict")
        self.assertEqual(c["support_families"], 1)
        self.assertEqual(c["remove_one"][0]["without"], [1, 2, 3])
        self.assertEqual(c["remove_one"][1]["state"], "support_only")
        self.assertFalse(c["remove_one"][2]["changes_state"])
        self.assertEqual(c["unpinned"], [2, 3, 4, 5])
        with self.assertRaises(SystemExit):
            self.cmd("weigh", self.study, "--expect", "wrong")
