from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.system.auto.literature.transfer import assess, mirror
from ml_system import explore, fieldwork, literature


def row(origin, url, **kwargs):
    return dict(origin=origin, title="New finding", url="https://" + url, **kwargs)


class Reading(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = Namespace(
            folder=self.root / "field",
            brief=self.root / "brief",
            public=[],
            expect=None,
            catalog=self.root / "local",
            encoder=None,
            device="cpu",
            limit=5,
            route=None,
            save_catalog=None,
        )
        self.args.brief.write_text(
            json.dumps(
                dict(
                    mechanism="noisy selection",
                    rival="shift",
                    traits=["temporal"],
                    transfers=[
                        dict(
                            field="ecology",
                            relation="shared samples",
                            breaks="missing strata",
                            test="resample",
                        )
                    ],
                )
            )
        )
        self.args.catalog.write_text(
            json.dumps(row("a", "doi.org/10.0000/A", traits=["Temporal"]))
        )

    def start(self, mode="open"):
        fieldwork.start(self.args.folder, fieldwork.plan("selection", mode=mode))

    def test_blind_before_file(self):
        self.start("blind")
        self.args.brief.unlink()
        with self.assertRaisesRegex(ValueError, "blind"):
            explore.run(self.args)

    def test_offline_before_network(self):
        self.start("offline")
        self.args.public = ["public topic"]
        with patch("ml_system.campaign.literature.discover") as discover:
            with self.assertRaisesRegex(ValueError, "boundary"):
                explore.run(self.args)
            discover.assert_not_called()

    def test_public_allowlist_and_replay(self):
        self.start()
        self.args.public = ["public words", "public words", "blocked request"]
        self.args.save_catalog = self.root / "snapshot"
        with patch(
            "ml_system.campaign.literature.discover",
            side_effect=[
                {
                    "results": [
                        dict(
                            title="Other",
                            doi="10.0000/b",
                            url="https://doi.org/10.0000/b",
                            has_update_metadata=True,
                        )
                    ]
                },
                OSError("private"),
            ],
        ) as discover:
            live = explore.run(self.args)
            self.assertEqual(
                [c.args[0] for c in discover.call_args_list],
                ["public words", "blocked request"],
            )
            self.assertEqual(live["crossref"][-1]["error"], "OSError")
        self.args.public = []
        self.args.catalog, self.args.save_catalog = self.args.save_catalog, None
        repeated = explore.run(self.args)
        for k in ("queue_digest", "sources_digest", "ledger"):
            self.assertEqual(live[k], repeated[k])
        self.assertEqual(fieldwork.audit(self.args.folder)["records"], 0)

    def test_invalid_queries(self):
        for s in [
            "https://url.com",
            "me@example.com",
            "/home/name",
            "a\nb",
            "api_key 123456",
            "a" * 200,
        ]:
            with self.assertRaises(ValueError):
                explore.collect("open", ["valid public", s], None)

    def test_transitive_family(self):
        source = [
            row("a", "doi.org/10.0000/A"),
            row("alias", "dx.doi.org/10.0000/a"),
            row("alias", "arxiv.org/abs/2401.00001v2"),
            row("copy", "arxiv.org/pdf/2401.00001.pdf"),
        ]
        groups, seen = explore.group(source, [])
        self.assertEqual((len(groups), seen), (1, 0))
        groups, seen = explore.group(source, [dict(source[-1], status="counter")])
        self.assertEqual((groups, seen), ([], 1))
        self.assertEqual(
            len(explore.group(source, [dict(source[-1], status="lead")])[0]), 1
        )

    def test_revisit(self):
        self.start()
        self.args.expect = fieldwork.audit(self.args.folder)["digest"]
        entry = row("a", "doi.org/10.0000/A", references=["b", "missing"])
        other = row("b", "example.org/b", references=["a"])
        self.args.catalog.write_text("\n".join(map(json.dumps, [entry, other])))
        fieldwork.record(
            self.args.folder,
            dict(
                origin="a",
                url=entry["url"],
                status="primary",
                finding="check",
                channel="papers",
                locator="figure",
                limit="sample",
                test="repeat",
            ),
        )
        with self.assertRaisesRegex(ValueError, "receipt"):
            explore.run(self.args)
        self.args.expect = None
        later = explore.run(self.args)
        self.assertEqual(later["missing_references"], ["missing"])
        self.assertEqual(later["backward_candidates"], ["b"])
        self.assertEqual(later["queue"][0]["cites_reviewed"], ["a"])
        self.assertEqual(later["possible_reprints"], [["a", "b"]])

    def test_uniform_tags_are_not_a_ranker(self):
        self.start()
        self.args.catalog.write_text(
            "\n".join(
                json.dumps(row(k, "example.org/" + k, traits=["temporal"]))
                for k in ("a", "b")
            )
        )
        result = explore.run(self.args)
        self.assertEqual(result["trait_audit"]["shared_by_all"], ["temporal"])
        self.assertTrue(result["trait_audit"]["warning"])
        self.assertEqual(result["queue"], [])

    def test_nonliteral_trait(self):
        self.start()
        result = explore.run(self.args)
        self.assertEqual(result["queue"][0]["lane"], "data_traits")
        self.assertIn("transfer/ecology", result["unrepresented"])
        self.args.route = "dense"
        with self.assertRaisesRegex(ValueError, "encoder"):
            explore.run(self.args)

    def test_no_forced_keyword_match(self):
        paths, _ = literature.retrieve(["", ""], ["one", "two"], ["one", "unseen"])
        for name, path in paths.items():
            self.assertEqual(path, [[0], []], name)
        with self.assertRaises(ValueError):
            literature.retrieve(
                ["x"], ["y"], ["z"], vectors=(np.ones((2, 2)), np.ones((1, 2)))
            )

    def test_unanticipated_link(self):
        titles = ["Forecast error", "Industrial inspection", "Other work", "Irrelevant"]
        bodies = ["rare defects sampling", "defects sampling", "rare", "unrelated"]
        links = explore.bridges(titles, bodies, {"direct": "forecast"}, [0])
        self.assertEqual(links, {1: (0, ["defects", "sampling"])})
        self.assertFalse(
            explore.bridges(titles, bodies, {"direct": "forecast sampling"}, [0])
        )

    def test_disagreeing_routes(self):
        paths, _ = literature.retrieve(
            ["alpha", "beta"],
            ["", ""],
            ["alpha"],
            vectors=(np.eye(2), np.array([[0.0, 1.0]])),
        )
        self.assertEqual(paths["words"], [[0]])
        self.assertEqual(paths["dense"], [[1, 0]])
        self.assertEqual(paths["hybrid"], [[0, 1]])
        self.assertEqual(literature.fuse([[1, 1, 1, 2], [2, 1]]), [1, 2])

    def test_pairing_includes_an_odd_center(self):
        rng = np.random.default_rng(7)
        for n in [24, 25, 100, 101]:
            draws = [mirror(rng, np.arange(n)) for _ in range(100)]
            self.assertTrue(all(len(set(row)) == 24 for row in draws))
            self.assertIn(n // 2, np.concatenate(draws))
            if n % 2 == 0:
                self.assertTrue(all(sum(row) == 12 * (n - 1) for row in draws))

    def test_held_values_do_not_change_choices(self):
        ids = list(map(str, range(48)))
        values = np.random.default_rng(42).random((48, 6))
        before = assess(values, ids, ids, 10)
        values[
            sorted(range(48), key=lambda i: sha256(ids[i].encode()).digest())[32:]
        ] = 0
        after = assess(values, ids, ids, 10)
        for name, row0 in before["designs"].items():
            row1 = after["designs"][name]
            self.assertEqual(row0["choices"], row1["choices"])
            self.assertEqual(row0["gap_mse"], row1["gap_mse"])
            self.assertEqual(row1["held_regret"], 0)
        self.assertEqual(after["designs"]["both"]["mean_distinct_queries"], 24)
