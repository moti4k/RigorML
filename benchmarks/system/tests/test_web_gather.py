from argparse import ArgumentParser
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from ml_system import gather, explore, fieldwork
from benchmarks.system.auto.web_study import propose, sensitivity


class OnlineResearch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ledger = self.root / "study"
        self.parser = ArgumentParser()
        cmds = self.parser.add_subparsers()
        gather.register(cmds)
        explore.register(cmds)
        self.brief = self.root / "brief"
        self.brief.write_text(
            json.dumps(
                dict(
                    mechanism="evidence selection",
                    rival="time shift",
                    transfers=[
                        dict(
                            field="statistics",
                            relation="correlation",
                            breaks="dependencies",
                            test="shuffle",
                        )
                    ],
                )
            )
        )

    def start(self, mode="open"):
        fieldwork.start(self.ledger, fieldwork.plan("private task", mode=mode))

    def call(self, *args, output="data"):
        return gather.run(
            self.parser.parse_args(
                ["gather", str(self.ledger), str(self.root / output), *map(str, args)]
            )
        )

    def queue(self, digest):
        return explore.run(
            self.parser.parse_args(
                [
                    "explore",
                    str(self.ledger),
                    str(self.brief),
                    "--catalog",
                    str(self.root / "data/catalog.jsonl"),
                    "--expect-sources",
                    digest,
                ]
            )
        )

    def test_reverse_updates_survive_catalog_replay(self):
        self.start()
        self.assertIn("updated-by", gather.endpoint("crossref", "public terms", 2))
        paper = {
            "DOI": "10.0000/a", "title": ["Original article"], "type": "journal-article",
            "updated-by": [{"DOI": "10.0000/B", "type": "retraction", "source": "publisher"}],
        }
        notice = {
            "DOI": "10.0000/b", "title": ["Notice"], "type": "journal-article",
            "update-to": [{"DOI": "10.0000/a", "type": "retraction", "source": "retraction-watch"}],
        }
        with patch.object(gather, "fetch", return_value=(
            {"message": {"items": [paper, notice]}}, "0" * 64
        )) as send:
            result = self.call("--query", "crossref", "public terms")
            send.assert_called_once()
        alert, = result["update_alerts"]
        self.assertEqual((alert["subject"], alert["notice"]), ("10.0000/a", "10.0000/b"))
        self.assertEqual(alert["action"], "hold_for_review")
        self.assertEqual(set(alert["sources"]), {"publisher", "retraction-watch"})
        self.assertEqual(self.queue(result["sources_digest"])["update_alerts"], [alert])

    def test_partial_notice_and_correction(self):
        self.start()
        paper = {
            "DOI": "10.0000/a", "title": ["Article"], "type": "journal-article",
            "updated-by": [{"DOI": "https://invalid", "type": "correction"}, None],
        }
        with patch.object(gather, "fetch", return_value=({"message": paper}, "0" * 64)):
            result = self.call("--query", "work", "10.0000/a")
        self.assertEqual(result["rows"], 1)
        self.assertEqual([x["kind"] for x in result["update_alerts"]], ["correction", "unknown"])
        for alert in result["update_alerts"]:
            self.assertIsNone(alert["notice"])
            self.assertEqual(alert["action"], "inspect_notice")

    def test_versions_group_without_suppressing_new_releases(self):
        def row(name, relation):
            return gather.parse("datacite", dict(
                id="10.0000/" + name,
                attributes=dict(
                    titles=[dict(title="Similar name")],
                    types=dict(resourceTypeGeneral="Dataset"),
                    relatedIdentifiers=[dict(relatedIdentifierType="DOI",
                                             relatedIdentifier="10.0000/parent",
                                             relationType=relation)],
                ),
            ), "data")
        a = row("a", "IsVersionOf")
        b = row("b", "IsVersionOf")
        c = row("c", "IsDerivedFrom")
        groups, _ = explore.group([a, b, c], [])
        self.assertEqual(groups, [[a, b], [c]])
        groups, known = explore.group([a, b, c], [dict(a, status="primary")])
        self.assertEqual(known, 1)
        self.assertEqual(groups, [[b], [c]])

    def test_blind_before_file(self):
        self.start("blind")
        with self.assertRaisesRegex(ValueError, "boundary"):
            self.call("--include", "not-there")

    def test_offline(self):
        self.start("offline")
        with patch.object(gather, "fetch") as send:
            with self.assertRaisesRegex(ValueError, "boundary"):
                self.call("--query", "work", "10.1234/abc")
            send.assert_not_called()

    def test_validate_all_before_fetch(self):
        self.start()
        with patch.object(gather, "fetch") as send:
            for service, text in [
                ("github", "file://local"),
                ("work", "https://secret"),
                ("citing", "something/else"),
                ("hacker", "search"),
            ]:
                with self.assertRaises(ValueError):
                    self.call("--query", "stats", "a subject", "--query", service, text)
            send.assert_not_called()
        self.assertIsNone(gather.NoRedirect().redirect_request())

    def test_failure_does_not_discard_success(self):
        self.start()
        with patch.object(
            gather,
            "fetch",
            side_effect=[
                HTTPError("x", 429, "throttled", {}, None),
                (
                    {
                        "items": [
                            {"title": "broken"},
                            {"title": "Q &amp; A", "question_id": 123},
                        ],
                        "backoff": 1,
                    },
                    "a",
                ),
            ],
        ) as send:
            report = self.call(
                "--query",
                "references",
                "10.1234/test",
                "--query",
                "work",
                "10.1234/test",
                "--query",
                "stats",
                "a topic",
                "--query",
                "stats",
                "different",
            )
            self.assertEqual(send.call_count, 2)
            self.assertNotIn("private", str(send.call_args_list))
            self.assertEqual(
                [r["status"] for r in report["requests"]],
                ["unavailable", "backoff", "leads", "backoff"],
            )
            self.assertEqual(report["rows"], 1)
            self.assertEqual(report["requests"][2]["skipped"], 1)
            self.assertEqual(fieldwork.audit(self.ledger)["records"], 0)

    def test_cache_integrity(self):
        self.start()
        args = ("--query", "github", "code search")
        with patch.object(
            gather, "fetch", return_value=({"items": [{"full_name": "a/b"}]}, "x")
        ) as send:
            report = self.call(*args, *args)
            old = self.root / "data"
            args = ("--reuse", old, report["receipt_sha256"], *args)
            next_report = self.call(*args, output="next")
            self.assertEqual(next_report["requests"][0]["status"], "reused")
            self.assertEqual(send.call_count, 1)
            self.assertEqual(report["sources_digest"], next_report["sources_digest"])
            (old / "catalog.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                self.queue(report["sources_digest"])
            with self.assertRaisesRegex(ValueError, "catalog changed"):
                self.call(*args, output="bad")
            (old / "receipt.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                self.call(*args, output="bad")
            self.assertEqual(send.call_count, 1)

    def test_graph_and_dedup(self):
        self.start()
        item = {
            "DOI": "10.1234/paper",
            "title": ["Shared study"],
            "type": "journal-article",
        }
        with patch.object(
            gather,
            "fetch",
            side_effect=[
                ({"message": {"items": [item]}}, "hash"),
                (
                    {
                        "resultList": {
                            "result": [
                                {
                                    "title": "Another version",
                                    "doi": "10.1234/PAPER",
                                    "id": "58",
                                    "source": "MED",
                                }
                            ]
                        }
                    },
                    "hash",
                ),
                (
                    {
                        "citationList": {
                            "citation": [
                                {"title": "Cites seed", "id": "58", "source": "MED"}
                            ]
                        }
                    },
                    "hash",
                ),
                (
                    {
                        "message": {
                            "DOI": "10.1234/paper",
                            "reference": [{"DOI": "10.1234/earlier"}],
                        }
                    },
                    "hash",
                ),
            ],
        ):
            r = self.call(
                "--query",
                "crossref",
                "topic",
                "--query",
                "europepmc",
                "topic",
                "--query",
                "citing",
                "19",
                "--query",
                "references",
                "10.1234/paper",
            )
        self.assertEqual((r["rows"], r["unread_families"]), (4, 2))
        self.assertEqual(r["unread_by_provider"]["crossref"]["only_here"], 0)
        q = self.queue(r["sources_digest"])
        self.assertEqual(len(q["queue"]), 2)
        self.assertEqual(sum(it["needs_title"] for it in q["queue"]), 1)
        self.assertIn("citation_walk", q["provider_check"])

    def test_wrong_seed(self):
        with patch.object(
            gather, "fetch", return_value=({"message": {"DOI": "10.1234/other"}}, "x")
        ):
            rows, report = gather.lookup("work", "10.1234/abc", 1)
            self.assertFalse(rows)
            self.assertEqual(report["status"], "unavailable")

    def test_no_external_destination_from_payload(self):
        for provider, row in [
            ("wikipedia", dict(id=11, title="A subject", key="//bad.example")),
            ("wiki-ru", dict(id=12, title="Тема", key="Тема")),
            (
                "datacite",
                dict(
                    id="10.1234/X",
                    attributes=dict(
                        titles=[dict(title="Dataset")],
                        types=dict(resourceTypeGeneral="Dataset"),
                    ),
                ),
            ),
        ]:
            r = gather.parse(provider, row, "topic")
            self.assertIn(
                r["url"].split("/")[2],
                ["en.wikipedia.org", "ru.wikipedia.org", "doi.org"],
            )
        with self.assertRaises(ValueError):
            gather.parse("github", {"full_name": "user/repo?secret=1"}, "topic")

    def test_provider_counterfactual(self):
        rows = [
            ("stats", "a", {"svm"}),
            ("crossref", "a", {"svm"}),
            ("pmlr", "b", {"bayes", "gaussian"}),
        ]
        candidate = propose.candidates(rows)
        self.assertEqual(candidate["votes"], {"radial": 1, "gaussian": 1})
        self.assertEqual(sensitivity.panel(candidate), candidate["panel"])
        self.assertNotIn("radial", sensitivity.panel(candidate, "stats"))

    def test_score_summary_and_sensitivity(self):
        base = propose.HERE
        scores = json.loads((base / "scores.json").read_bytes())["results"]
        choices = json.loads((base / "decisions.json").read_bytes())
        self.assertEqual(
            sensitivity.review(choices, scores),
            json.loads((base / "sensitivity.json").read_bytes()),
        )
        for arm, r in scores.items():
            self.assertEqual(set(r["tasks"]), set(propose.TOPICS))
            self.assertAlmostEqual(
                r["mean"],
                sum(v["mean"] for v in r["tasks"].values()) / len(propose.TOPICS),
            )
            for task, row in r["tasks"].items():
                self.assertEqual(row["panel"], choices[arm][task]["panel"])
                self.assertEqual(len(row["scores"]), 5)
                self.assertAlmostEqual(row["mean"], sum(row["scores"]) / 5)
                self.assertLessEqual(row["total_seconds"], 300)
