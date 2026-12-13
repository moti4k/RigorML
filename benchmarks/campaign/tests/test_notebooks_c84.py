import gzip
import json
import unittest

from benchmarks.campaign.notebook_build import analyze
from ml_system.campaign import atlas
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

    def test_count_paths_once_per_program(self):
        from ml_system.campaign.notebooks import paths
        row = dict(steps=[[label] for label in "ABBC"], edges=[[0, 1, "x"], [2, 3, "y"]])
        self.assertFalse(list(paths(row, 3)))  # Identical method names at different sites.
        row["edges"].append([1, 3, "y"])
        self.assertEqual(list(paths(row, 3)), [(("A", "x", "B", "y", "C"), [0, 1, 3])])
        cohort = self.catalog.patterns(method="features:tfidf", length=3)
        self.assertEqual(cohort["programs"], 2690)
        self.assertEqual(cohort["patterns"][0]["programs"], 53)
        self.assertEqual(cohort["with_matching_path"], 373)
        self.assertTrue(all(x["programs"] <= 373 for x in cohort["patterns"]))
        for item in cohort["patterns"]:
            for ref in item["examples"]:
                actual = paths(self.catalog.get(ref["id"]), 3)
                self.assertIn((tuple(item["path"]), ref["nodes"]), actual)
        contest = "name-that-llm"
        hidden = self.catalog.patterns(contest=contest, exclude=[contest])
        self.assertEqual(hidden["programs"], 0)
        direct = self.catalog.patterns(method="features:tfidf", direct=True, track="notebooks")
        self.assertGreater(direct["with_matching_path"], 0)
        self.assertLess(direct["programs"], cohort["programs"])
        with self.assertRaises(ValueError):
            self.catalog.patterns(method="typo")

    def test_self_contained_atlas(self):
        slug = "cure-bench"
        data = atlas.dataset(self.catalog, contest=slug)
        self.assertTrue(data["programs"])
        self.assertTrue(all(slug in row["tags"] for row in data["programs"]))
        with self.assertRaises(ValueError):
            atlas.dataset(self.catalog, contest=slug, exclude=["Cure_Bench"])
        selected = atlas.dataset(self.catalog)
        self.assertEqual(len(selected["programs"]), 2531)
        self.assertEqual(sum(bool(row["edges"]) for row in selected["programs"]), 867)
        self.assertEqual(len(selected["reports"]), 63)
        self.assertTrue(all(row["matches"] for row in selected["programs"]))
        payload = {"value": "</script><script>unexpected()"}
        view = atlas.render(payload, "ru")
        self.assertNotIn(payload["value"], view)
        self.assertIn('lang="ru"', view)
        embedded = view.split('id="records">', 1)[1].split('</script>', 1)[0]
        self.assertEqual(json.loads(embedded), payload)
