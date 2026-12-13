import gzip
import json
import unittest

from benchmarks.campaign.notebook_build import analyze
from ml_system.campaign.notebooks import Catalog, NAME, compare, diagram


class NotebookIndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = Catalog()

    def test_stats_reconcile(self):
        report = self.catalog.report
        self.assertEqual(len(self.catalog.ids), 84907)
        self.assertEqual(sum(r[2] for r in self.catalog.rows), report["edges"])
        self.assertEqual(sum(bool(r[2]) for r in self.catalog.rows), report["programs"]["graphs"])
        self.assertEqual(sum(bool(r[-1]) for r in self.catalog.rows), report["programs"]["ranked_author"])
        with gzip.open(self.catalog.root / (NAME + "-selection.jsonl.gz")) as f:
            receipts = [json.loads(line) for line in f]
        self.assertEqual(len(receipts), sum(report["direct_status"].values()))
        self.assertEqual(len({r["version"] for r in receipts}), len(receipts))

    def test_lookup_and_explicit_exclusion(self):
        results = self.catalog.search("tfidf", track="notebooks", direct=True, edges_only=True, limit=3)
        self.assertEqual(len(results), 3)
        for row in results:
            self.assertTrue(row["edges"])
            self.assertIn("features:tfidf", row["methods"])
            self.assertTrue(any("Scripts" in r["track_ranks"] and r["linkage"] == "author-id"
                                for r in row["author_matches"]))
        slug = results[0]["contests"][0]
        with self.assertRaises(ValueError):
            self.catalog.get(results[0]["id"], exclude=[slug.upper()])
        self.assertFalse(self.catalog.search(contest=slug, exclude=[slug]))
        self.assertFalse(self.catalog.search("neveranactualmethodterm"))

    def test_graph_and_comparison(self):
        a = self.catalog.get("0a33df7bcd8976b8")
        b = self.catalog.get("38f960c3467142f9")
        diff = compare(a, b)
        self.assertIn("features:tfidf", diff["methods"]["shared"])
        self.assertIn("validation:grouped-cv", diff["methods"]["only_first"])
        self.assertIn("unknown", diff["effect"])
        self.assertIn("passes_explicit_value", diagram(a))
        self.assertEqual(len(a["edges"]), len({tuple(edge) for edge in a["edges"]}))
        self.assertTrue(all(u != v for u, v, _ in a["edges"]))

    def test_multiple_calls_on_a_line(self):
        sample = analyze(b"from sklearn.preprocessing import StandardScaler\n"
                         b"p = StandardScaler(); q = StandardScaler()")
        self.assertEqual(len(sample["steps"]), 2)
        self.assertNotEqual(sample["steps"][0][4], sample["steps"][1][4])
