from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.system import lab_report as results
from ml_system import lab, lab_agents, code_analogies, semantic_dense
from ml_system.campaign import research_index as index
from ml_system.campaign import scoped_index as scoped
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.semantic import retrieve

ROOT = Path(__file__).resolve().parents[1]


class LabEvidenceTests(unittest.TestCase):
    def test_paired_results_and_entries(self):
        logged = read(ROOT / "lab-results.json")
        legacy = read(results.LEGACY)["panels"]
        entries = read(ROOT / "lab-entries.json")
        self.assertEqual(results.compare_all(logged, legacy), logged["comparisons"])
        for side, data in entries.items():
            self.assertEqual(len(data), 12)
            for name, script in data.items():
                self.assertEqual(lab_agents.digest(script["source"]), script["receipt"]["source"])
                expected = logged["revisions"][name+"-42"]["original" if side == "raw-codex" else "revision"]
                self.assertEqual(sha256(script["source"].encode()).hexdigest(), expected)
        for k, row in logged["safe-codex"]["panels"].items():
            self.assertEqual(row["control"], logged["final-codex"]["panels"][k]["control"])
            if row["reason"] != "confirmed":
                self.assertEqual(row["score"], row["control"])
        with self.assertRaises(ValueError):
            results.compare({"a": 0.1}, {"b": 0.2}, legacy)

    def test_fusion_and_rank(self):
        raw = semantic_dense.BM25(["macro forest trees", "rainforest"])
        scores = raw.score("forest")
        self.assertGreater(scores[0], scores[1])
        values = semantic_dense.fuse([[0, 0, 2], [1, 2]], 3)
        self.assertEqual(semantic_dense.rank(values, [True]*3, 1), [2])
        self.assertEqual(semantic_dense.rank(values, [False]*3, 3), [])
        self.assertTrue(np.all(semantic_dense.fuse([[]], 3) == 0))
        data = read(ROOT / "lab-dense.json")
        self.assertEqual(data["cases"], sha(ROOT / "semantic-pilot.json"))
        for panel in data["comparisons"].values():
            self.assertEqual(len(panel["ranks"]), 60)
            self.assertTrue(all(len(item) == 3 for item in panel["ranks"].values()))

    def test_code_traces(self):
        q = "character and word tfidf sparse text features"
        hits = retrieve(q)
        self.assertEqual(code_analogies.connect(q, hits, exclude=["held"]), [])
        with patch("ml_system.code_analogies.catalog") as catalog:
            self.assertEqual(code_analogies.connect(q, []), [])
            catalog.assert_not_called()
        examples = code_analogies.connect(q, hits)
        self.assertTrue(examples)
        for item in examples:
            self.assertIn(item["method"], item["edge"])
            self.assertEqual([s[0] for s in item["sites"]], item["edge"][::2])
            self.assertTrue(item["source"].startswith("https://"))

    def test_drilldown_obeys_embargo(self):
        import sqlite3
        with sqlite3.connect(":memory:") as db:
            db.executescript(index.SCHEMA)
            db.execute("insert into method values('test','a','title','test','{}')")
            for i, contest in enumerate(("held", "mirror", "free")):
                url = "copy" if i < 2 else "permitted"
                db.execute("insert into evidence values(?,?,?,?,?,?)",
                           (str(i), index.KIND_ORDER[0], contest, 1, url, "{}"))
                db.execute("insert into method_evidence values(?,?)", ("test", str(i)))
                db.execute("insert into source_scope values(?,?,?)", (contest, url, str(i)))
            item = scoped.details(db, "test", exclude=["held"])
            self.assertEqual(item["source_count"], 1)
            self.assertEqual([r["contest"] for r in item["sources"]], ["free"])
            for slug in ("held", "mirror"):
                with self.assertRaises(ValueError):
                    scoped.pipeline(db, slug, 1, exclude=["held"])

    def test_authored_review_binds_independent_files(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = SimpleNamespace(run={"lab": {"engine": "author", "models": {}}}, root=root, id="r")
            blob = {"packets": {k: {"options": {}, "observations": []} for k in ("a", "b")}}
            result = dict(hypothesis="H", observable="O", falsifier="F", transfer="T", reference="none",
                          code="def fit(x, y, *, metric, seed): return None")
            with patch.object(lab_agents, "codex", side_effect=lambda *a, **k: (dict(result), {})):
                frozen = lab.freeze(run, {}, blob)
            self.assertEqual(len(frozen["queue"]), 1)
            self.assertEqual(frozen["queue"][0]["authors"], ["a", "b"])
            (root / "draft-a.py").write_text("raise ValueError()")
            with self.assertRaisesRegex(ValueError, "artifact"):
                lab.freeze(run, {}, blob)


if __name__ == "__main__":
    unittest.main()
