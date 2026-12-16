import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.system.auto.literature_growth import study
from ml_system.auto import frontier as f, inquiry, seal


class WiderSearch(unittest.TestCase):
    def test_isolation(self):
        base = {"v1/a": ["train"]}
        old, more, held = study.benchmark(
            base, dict(base, **{"v300/test": ["masked"], "v4/extra": ["new"]})
        )
        self.assertNotIn("masked", more.postings)
        self.assertNotIn("new", old.postings)
        self.assertEqual(list(held["300"]), ["v300/test"])
        self.assertEqual(f.fuse(["a", "a", "z"], ["z", "b"])[0], "z")
        with self.assertRaises(ValueError):
            f.combined(
                dict(records={}, volumes={}),
                dict(records={"v1/a": []}, volumes={"1": {"indexed": 2}}),
            )

    def test_wide_offline(self):
        with patch.object(f, "urlopen", side_effect=AssertionError):
            d = f.explore("hyperparameter transfer", 3, wide=True)
            a = f.explore("hyperparameter transfer", 3)
            self.assertEqual(d["core_suggestions"], a["suggested_terms"])
            self.assertGreater(d["coverage"], a["coverage"])
            self.assertTrue(all(x["status"] == "unreviewed" for x in d["direct"]))
            self.assertFalse(f.explore("zxqazxsdf", wide=True)["direct"])

    def test_missing_extra_preserves_base_and_version_links(self):
        rows = [
            dict(title="One-Step: Ahead", doi="a"),
            dict(title="ONE STEP ahead", doi="b"),
            dict(title="Other"),
            {},
        ]
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(f, "SUPPLEMENT", Path(t) / "absent"),
            patch.object(
                inquiry.literature, "discover", return_value=dict(results=rows)
            ),
            patch.object(inquiry, "_repositories", side_effect=TimeoutError),
        ):
            result = inquiry.lookup("regression variance")
            self.assertEqual(result["crossref"]["repeated_title_groups"], [[0, 1]])
            self.assertEqual(result["crossref"]["items"], rows)
            self.assertTrue(result["proceedings"]["items"])
            self.assertEqual(result["proceedings"]["expanded"]["status"], "unavailable")

    def test_panel_results(self):
        d = json.loads((study.HERE / "results.json").read_bytes())
        self.assertEqual(d["core"], seal.sha(f.INDEX))
        self.assertEqual(d["extra"], seal.sha(f.SUPPLEMENT))
        self.assertEqual(d["plan"], seal.sha(study.HERE / "PLAN.md"))
        self.assertEqual(set(d["volumes"]), set(study.TARGETS))
        for vol, part in d["volumes"].items():
            self.assertEqual(study.summarize(part["ranks"]), part["scores"])
            self.assertEqual(len(part["ranks"]), part["eligible"])
            self.assertTrue(all(k.startswith("v" + vol + "/") for k in part["ranks"]))
        self.assertEqual(study.rule(d["volumes"]), d["decision"])

    def test_unseen_volumes(self):
        from benchmarks.system.auto.literature_growth import confirm

        v = json.loads((study.HERE / "validation.json").read_bytes())
        self.assertEqual(v["decision"], confirm.assess(v["volumes"]))
        self.assertEqual(v["algorithm"], seal.sha(study.__file__))
        self.assertEqual(v["reference"], seal.sha(study.HERE / "independent.json"))
        self.assertEqual(v["plan"], seal.sha(study.HERE / "CONFIRM.md"))
        self.assertFalse(v["decision"]["passed"])
        self.assertEqual(set(v["volumes"]), set(confirm.VOLUMES))
        for name in (f.INDEX, f.SUPPLEMENT):
            self.assertFalse(
                set(confirm.VOLUMES) & set(json.loads(name.read_bytes())["volumes"])
            )
        for part in v["volumes"].values():
            self.assertEqual(study.summarize(part["ranks"]), part["scores"])
