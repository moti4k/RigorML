from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.campaign import notebook_archive, notebook_build, notebook_snapshot
from ml_system.campaign import effects, research_index


class SourceTest(unittest.TestCase):
    def test_comparisons(self):
        self.assertEqual(len({r["url"] for r in effects.checked_effects(effects.EFFECTS)}), 47)
        self.assertEqual(effects.summary()["reports"], 55)
        with research_index.materialize(research_index.DEFAULT) as p, research_index.connect(p) as db:
            known = set(db.execute("select contest, rank, url from primary_writeup where topic_status='primary_text_available'"))
        for r in effects.checked_effects(effects.EFFECTS):
            self.assertIn((r["contest"], r["rank"], r["url"]), known)
        pair = effects.search("DART", limit=2)
        self.assertEqual(Counter(r["outcomes"]["lb"] for r in pair), {"better": 1, "worse": 1})
        self.assertFalse(effects.search("DART", exclude=[pair[0]["contest"]]))
        self.assertFalse(effects.search("DART", exclude=[pair[0]["contest"].upper().replace("-", "_")]))
        self.assertFalse(effects.search("DART", panel="cv", direction="worse"))

    def test_track_projection_and_handle(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "projection.csv"
            p.write_text("1,Scripts,250\n2,Scripts,251\n1,Competitions,3\n4,Discussion,1\n")
            self.assertEqual(notebook_snapshot.rankings(p), {"1": {"Scripts": 250, "Competitions": 3}})
        refs = notebook_archive.metadata(b"author,ref,isPrivate\nX,a/foo,False\nX,b/foo,False\nX,c/bar,True\n")
        self.assertEqual(refs, {("X", "foo"): {"a/foo", "b/foo"}})

    def test_calls_are_inert_and_duplicates_ignore_outputs(self):
        def run(value):
            cell = dict(cell_type="code", source="raise SystemExit()\nfrom sklearn.svm import SVC\n"
                        "x = df.groupby('private-text')\n", outputs=[value])
            return notebook_build.analyze(json.dumps({"cells": [cell]}).encode())
        a, b = run(1), run(2)
        self.assertEqual(a, b)
        self.assertEqual(a["steps"][0][:4], ["features:group-aggregation", 1, 3, "heuristic"])
        self.assertNotIn("private-text", str(a))
        self.assertEqual(a["edges"], [])

    def test_pipeline_edge(self):
        record = notebook_build.analyze(b"from sklearn.pipeline import make_pipeline\n"
            b"from sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LogisticRegression\n"
            b"pipe = make_pipeline(StandardScaler(), LogisticRegression())")
        self.assertTrue(any(rel == "declared_step_order" for _, _, rel in record["edges"]))

    def test_extra_constructors_need_resolved_imports(self):
        code = b"""from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures as P
from sklearn.neighbors import KNeighborsClassifier
model = make_pipeline(P(), KNeighborsClassifier())
"""
        record = notebook_build.analyze(code)
        self.assertTrue(any(rel == "declared_step_order" for _, _, rel in record["edges"]))
        for replacement in [b"from unrelated import PolynomialFeatures as P", b"P = other"]:
            shadow = notebook_build.analyze(code.replace(b"model =", replacement + b"\nmodel ="))
            self.assertFalse(shadow["edges"])
