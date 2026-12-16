import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.system.auto.long_search.run import data
from ml_system.auto import (
    directions as m,
    frontier as f,
    inquiry,
    open_search as engine,
    seal,
)


class Publisher(unittest.TestCase):
    def test_inventory(self):
        doc = json.loads(f.INDEX.read_bytes())
        self.assertEqual(
            len(doc["records"]), sum(x["indexed"] for x in doc["volumes"].values())
        )
        self.assertGreater(len(doc["records"]), 10000)
        for k, r in doc["records"].items():
            self.assertRegex(k, r"^v[0-9]+/[a-zA-Z0-9_-]+$")
            self.assertEqual(sorted(set(r)), r)

    def test_no_invented_anchors(self):
        with patch.object(f, "urlopen", side_effect=AssertionError):
            a = f.explore("zxqazxsdf")
            self.assertFalse(a["direct"] or a["adjacent"])
            b = f.explore("нелинейная регрессия", 2)
            self.assertTrue(b["direct"])
            self.assertTrue(all("regression" not in x["terms"] for x in b["adjacent"]))
            key = b["direct"][0]["ref"]
            self.assertNotIn(key, [x["ref"] for x in f.explore("", 2, [key])["direct"]])
            with self.assertRaises(ValueError):
                f.explore("", pivots=["https://example.org"])
            with self.assertRaises(ValueError):
                f.explore("x", add=["1/../../"])

    def test_fail_closed(self):
        html = b'<div class="paper"><p class="title">A graph &amp; a tree</p><a href="https://proceedings.mlr.press/v1/a.html">abs</a></div>'
        self.assertEqual(f.volume(1, html)["records"], {"v1/a": ["graph", "tree"]})
        for val in [
            html + html,
            b"",
            html.replace(b"v1/", b"v2/"),
            html.replace(b"press", b"danger"),
        ]:
            with self.assertRaises(ValueError):
                f.volume(1, val)

    def test_missing_evidence(self):
        with TemporaryDirectory() as t:
            rows = f.local_trials("projection", Path(t))
            self.assertTrue(rows)
            self.assertTrue(all("observation" not in r for r in rows))
        for row in json.loads((f.HERE / "trial_notes.json").read_bytes()):
            self.assertEqual(seal.sha(f.HERE.parents[1] / row["report"]), row["sha256"])

    def test_metadata_does_not_establish_a_result(self):
        with (
            patch.object(inquiry.literature, "discover", side_effect=TimeoutError),
            patch.object(inquiry, "_repositories", return_value=dict(results=[])),
        ):
            r = inquiry.lookup("new features calibration")
            self.assertEqual(r["crossref"]["status"], "unavailable")
            self.assertEqual(r["proceedings"]["status"], "unreviewed")
            self.assertTrue(r["proceedings"]["items"])
            for item in r["proceedings"]["items"]:
                self.assertNotIn("id", item)


class Projections(unittest.TestCase):
    def test_analytic_rotation(self):
        x = np.random.default_rng(3).normal(size=(4000, 5))
        x -= x.mean(axis=0)
        unit = np.array([1.0, -2.0, 1.0, 0, 0]) / np.sqrt(6)
        y = ((x @ unit) ** 2)[:, None]
        axis = np.array(m.directions(x, y)[0]["weights"])
        self.assertGreater(abs(axis @ unit) / np.linalg.norm(axis), 0.98)

    def test_future_cannot_change_training(self):
        x = np.random.default_rng(8).normal(size=(110, 6))
        x[:, 2] = 0
        with threadpool_limits(limits=1):
            for classes in (1, 2, 4):
                y = np.arange(100) % classes if classes > 1 else x[:100, 0] * x[:100, 3]
                p, s = m.propose(x[:100], y, x[100:], classes)
                q, t = m.propose(
                    x[:100], y, np.vstack([x[100:], x[100:] * 1000]), classes
                )
                self.assertEqual(set(p), set(m.PLAIN + m.AXES + m.LEARNED))
                self.assertEqual(s, t)
                for k, v in p.items():
                    np.testing.assert_allclose(v, q[k][:10], atol=1e-8)
                    if classes > 1:
                        np.testing.assert_allclose(v.sum(axis=1), 1)
        with self.assertRaises(ValueError):
            m.propose(x[:100], np.ones(100), x[100:], 2)

    def test_export_and_private_grading(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ["diabetes", "wine"]:
                table, card = data(name, 8)
                path = root / (name + ".csv")
                table.to_csv(path, index=False)
                exchange = root / name
                receipt = engine.export(exchange, path, card)
                out = root / (name + "_out")
                head = m.export(exchange, out, receipt, 551, 3)
                details = seal.load(out / "directions.json", head)
                entries = [
                    ("native_" + k, Path(m.__file__), out / (k + ".csv"))
                    for k in details["forecasts"]
                ]
                study = root / (name + "_study")
                key = engine.freeze(study, path, card, entries, "native_linear", False)
                engine.audit(study, path, key, entries)
                with (exchange / "query.csv").open("a") as h:
                    h.write("\n")
                with self.assertRaises(ValueError):
                    m.export(exchange, root / "bad", receipt, 551, 3)
