"""Offline checks for the stand-alone transfer records."""

import json
from pathlib import Path
import unittest
from urllib.parse import urlsplit


CARDS = Path(__file__).resolve().parents[1] / "lab-transfers.json"
SLUG = r"^[a-z0-9]+(?:-[a-z0-9]+)*$"


class TransferRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = json.loads(CARDS.read_text(encoding="utf-8"))

    def test_distinct_contests_and_methods(self):
        self.assertIsInstance(self.cards, list)
        self.assertGreaterEqual(len({card["contest"] for card in self.cards}), 3)
        self.assertGreaterEqual(len({card["method"] for card in self.cards}), 3)
        self.assertEqual(len(self.cards), len({card["id"] for card in self.cards}))

    def test_transfer_design(self):
        for card in self.cards:
            with self.subTest(card=card["id"]):
                for key in ("id", "contest", "method"):
                    self.assertRegex(card[key], SLUG)
                for key in ("title", "mechanism", "experiment", "scope", "failure"):
                    self.assertIsInstance(card[key], str)
                    self.assertTrue(card[key].strip(), key)
                for key, minimum in (("terms", 2), ("requires", 1), ("stages", 3)):
                    items = card[key]
                    self.assertIsInstance(items, list)
                    self.assertGreaterEqual(len(items), minimum)
                    self.assertTrue(all(isinstance(s, str) and s.strip() for s in items))
                    self.assertEqual(len(items), len({s.strip().casefold() for s in items}))
                for capability in card["requires"]:
                    self.assertRegex(capability, SLUG)

    def test_primary_sources_and_rank_scope(self):
        for card in self.cards:
            with self.subTest(card=card["id"]):
                rank = card["rank"]
                if rank is not None:
                    self.assertIs(type(rank), int)
                    self.assertGreater(rank, 0)
                    self.assertTrue(card["evidence"])
                urls = [card["source"], card["paper"]]
                if card["evidence"]:
                    urls.append(card["evidence"])
                self.assertEqual(len(urls), len(set(urls)))
                for url in urls:
                    parts = urlsplit(url)
                    self.assertEqual(parts.scheme, "https")
                    self.assertTrue(parts.hostname and parts.path)
                    self.assertIsNone(parts.username)
                source = urlsplit(card["source"])
                self.assertRegex(card["source_sha256"], r"^[0-9a-f]{64}$")
                if source.hostname == "github.com":
                    self.assertRegex(source.path, r"^/[^/]+/[^/]+/blob/[0-9a-f]{40}/.+$")
                    self.assertRegex(source.fragment, r"^L[1-9]\d*-L[1-9]\d*$")
                    start, end = source.fragment[1:].split("-L")
                    self.assertLessEqual(int(start), int(end))
