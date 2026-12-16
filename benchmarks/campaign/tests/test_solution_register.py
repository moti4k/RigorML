from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from benchmarks.campaign.solution_register import mentions
from ml_system.campaign import solutions as lib
from ml_system.trading import market_tracks


class SolutionRegisterTests(unittest.TestCase):
    def command(self, *args):
        return subprocess.check_output([sys.executable, "-S", "-m", "superml", *args],
                                       cwd=lib.ROOT.parents[2], text=True)

    def test_archive_counts_and_integrity(self):
        rows, rules, info = lib.catalog()
        self.assertEqual(len(rows), len({r["url"] for r in rows}))
        self.assertEqual((len(rows), info["slots"], info["contests"]), (3501, 2960, 627))
        self.assertEqual((len(rules), info["reported_comparisons"]), (50, 75))
        self.assertEqual(info["earlier_hits"] + info["newly_matched"] - info["legacy_only"], info["hits"])
        self.assertEqual(sum(len(r["methods"]) for r in rows if r["kind"] == "primary"), info["mentions"])
        for row in rows:
            if row["kind"] == "directory":
                self.assertFalse(row["methods"])
            if row["kind"] == "organizer":
                self.assertTrue(row["test"])
                self.assertGreaterEqual(len(row["path"]), 2)
        with TemporaryDirectory() as folder:
            for name in ("register-2431.json.gz", "meta-2431.json", "methods.tsv", "paths.json"):
                Path(folder, name).write_bytes((lib.ROOT / name).read_bytes())
            Path(folder, "paths.json").write_text("{}")
            with self.assertRaises(ValueError):
                lib.read_catalog(Path(folder))

    def test_known_paths_and_negatives(self):
        queries = json.loads((lib.ROOT / "queries.json").read_bytes())
        self.assertEqual(len(queries), 12)
        for text, slug in queries.items():
            with self.subTest(text=text):
                self.assertIn(slug, {r["contest"] for r in lib.search(text, limit=3)})
                self.assertEqual(lib.related(text)[0]["contest"], slug)
        self.assertEqual(lib.search("unknownwordxyz"), [])
        self.assertEqual(lib.related("tabular classification"), [])
        self.assertEqual(lib.search("сегментация облаков на спутниковых снимках")[0]["contest"], "cloud-cover")

    def test_stage_restrictions_and_source_coverage(self):
        rows = lib.search(method="catboost", stage="model", kind="primary")
        self.assertTrue(rows)
        self.assertTrue(all(r["focus"] == "catboost" and r["mentions"]["catboost"]["line"] > 0 for r in rows))
        self.assertFalse(lib.search(method="catboost", stage="inference"))
        self.assertEqual([r["rank"] for r in lib.search(contest="kelp-wanted")], [1, 2, 3])
        self.assertTrue(all("test" not in r for r in lib.search(kind="directory")))
        with self.assertRaises(ValueError):
            lib.search(method="imaginary")
        self.assertFalse(lib.search(contest="kelp-wanted", exclude=["kelp-wanted"]))

    def test_source_exclusions_and_export(self):
        rows = lib.search(kind="primary")
        slug = rows[0]["contest"]
        for key in (slug, f"c/{slug}", rows[0]["url"]):
            self.assertFalse(lib.search(contest=slug, exclude=[key]))
        with TemporaryDirectory() as temp:
            path = Path(temp, "out.html")
            self.command("solutions", "--html", path, "--exclude", "kelp-wanted", "--kind", "organizer")
            raw = path.read_text().split('type="application/json">')[1].split("</script>")[0]
            contents = json.loads(raw)["rows"]
            self.assertEqual(len(contents), 33)
            self.assertNotIn("kelp-wanted", {r["contest"] for r in contents})
            self.assertNotIn("<", raw)

    def test_automatic_routes_do_not_open_blind_sources(self):
        args = ["brief", "satellite kelp masks", "--json"]
        self.assertEqual(json.loads(self.command(*args))["solution_paths"][0]["contest"], "kelp-wanted")
        for extra in (["--exclude", "kelp-wanted"], ["--source", "paper"], ["--unavailable", "target-history"]):
            self.assertNotIn("solution_paths", json.loads(self.command(*args, *extra)))
        for text in ("startup funding prediction", "market basket prediction", "inventory demand trend"):
            self.assertEqual(market_tracks(text), [])
        self.assertEqual(market_tracks("prediction markets"), ["binary"])
        self.assertEqual(market_tracks("funding rate forecast"), ["perpetual"])

    def test_text_fingerprint_and_caution(self):
        import re
        pattern = re.compile("(?P<hard_negatives>hard negatives)")
        line = "hard negatives did not help"
        record = mentions(pattern, "title\n" + line + "\nhard negatives")
        self.assertEqual(record["hard-negatives"], [2, sha256(line.encode()).hexdigest(), True])
