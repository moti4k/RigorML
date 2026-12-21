"""Regression cases for evidence boundaries, paper routes and matched controls."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import contextlib
import io
import json
from unittest import TestCase
from unittest.mock import patch

from benchmarks.system.auto.connections import build, bends
from ml_system.auto import connections as kg, evidence_routes as routes, knowledge, scout


class Connections(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = kg.graph()
        cls.r = routes.Review(cls.g)

    def test_graph_integrity(self):
        edges = self.g["edges"]
        self.assertEqual(len(self.r.nodes), len(self.g["nodes"]))
        self.assertEqual(set(self.r.nodes), {e[k] for e in edges for k in ("source", "target")})
        self.assertEqual(len(edges), len({json.dumps(e, sort_keys=True) for e in edges}))
        self.assertEqual(self.g["counts"]["kinds"]["ranked_solution"], 146)
        self.assertEqual(self.g["counts"]["relations"]["author_reports"], 75)
        for link in edges:
            if link["relation"] == "feeds":
                self.assertEqual(link["source"].rsplit("/", 1)[0], link["target"].rsplit("/", 1)[0])
            if link["relation"] in ("improved", "regressed", "unchanged", "retested"):
                self.assertIn(
                    self.r.nodes[link["target"]]["kind"], {"comparison", "development_task"}
                )

    def test_code_and_metadata_are_not_treated_as_effects(self):
        self.assertEqual(self.g["coverage"]["neurips"], 19187)
        self.assertEqual(self.g["coverage"]["pmlr"], 31233)
        for key, row in self.r.nodes.items():
            if row["kind"] == "title_lead":
                self.assertFalse(self.r.out[key])
                self.assertTrue(all(e["relation"] == "title_overlap" for e in self.r.incoming[key]))
        calls = [e for e in self.g["edges"] if e["relation"] == "static_link"]
        self.assertEqual(len(calls), 2354)
        for e in calls:
            site = self.r.nodes["program/" + e["example"]]
            self.assertEqual(
                ["call/" + site["sites"][str(i)][0] for i in e["sites"]], [e["source"], e["target"]]
            )
            for endpoint in ["source", "target"]:
                self.assertLessEqual(e["programs"], self.r.nodes[e[endpoint]]["programs"])

    def test_chains_require_the_same_middle_call(self):
        self.assertEqual(self.g["coverage"]["label_compositions"], 55179)
        chains = [n for n in self.g["nodes"] if n["kind"] == "code_chain"]
        self.assertEqual(len(chains), 5583)
        for path in chains:
            key = path["id"]
            self.assertEqual(len(set(path["sites"])), 3)
            self.assertEqual(self.r.linked(key, "seen_in"), ["program/" + path["example"]])
            self.assertEqual(self.r.linked(key, "at_step"), ["call/" + k for k in path["calls"]])
            program = self.r.nodes["program/" + path["example"]]
            self.assertEqual([program["sites"][str(i)][0] for i in path["sites"]], path["calls"])
        example = self.r.packet("shape", [])["chain_example"]
        self.assertEqual(
            set(example["matched_calls"]),
            {"features:polynomial-interactions", "model:ridge-regression"},
        )
        self.assertIsNone(self.r.packet("budget", [])["chain_example"])

    def test_contrasts(self):
        links = [e for e in self.g["edges"] if e["target"].startswith("dataset/")]
        self.assertEqual(len(links), 600)
        self.assertEqual(len(set((e["source"], e["target"]) for e in links)), 600)
        tables = {name: kg.load(kg.ROOT / name) for name in set(e["report"] for e in links)}
        for e in links:
            value = tables[e["report"]]
            for part in e["locator"].split("/")[1:]:
                value = value[part]
            self.assertEqual(value, e["after"])
            self.assertEqual(e["delta"], e["before"] - value)
        view = self.r.packet("shape", [])["development_vs_controls"]
        self.assertEqual(
            view["recipe/hinges"]["outcomes"], dict(improved=17, regressed=2, unchanged=1)
        )
        self.assertEqual(view["recipe/hinges"]["extremes"]["regressed"]["task"], "dataset/biomass")
        self.assertEqual(view["recipe/hinges vs shallow"]["outcomes"]["improved"], 8)
        self.assertEqual(view["recipe/hinges vs hist"]["outcomes"]["improved"], 12)
        self.assertEqual(view["recipe/hinges vs extra"]["outcomes"]["improved"], 10)
        self.assertEqual(len(self.r.packet("ensemble", [])["blend_recipes"]), 21)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            routes.summary([links[0], links[0]])

    def test_no_extrapolation_from_other_populations(self):
        view = self.r.packet("shape", [], metric="rmse", split="ordered")
        for group in view["development_vs_controls"].values():
            self.assertEqual(sum(group["outcomes"].values()), 3)
        self.assertEqual(self.r.packet("fills", [])["development_vs_controls"], {})
        self.assertNotIn("improved", self.r.packet("fills", [])["code_only"])

    def test_conditions_and_routes(self):
        topics = kg.load(kg.DATA / "topics.json")
        for k, r in topics.items():
            view = self.r.packet(k, [])
            self.assertTrue(view["papers_and_proposed_tests"])
            self.assertTrue(view["alternative"]["check"])
            self.assertIn("locations", view["code_only"])
            for p in view["papers_and_proposed_tests"]:
                self.assertEqual(p["locator"], "Abstract")
                self.assertRegex(p["abstract_sha256"], r"^[a-f0-9]{64}$")
                self.assertTrue(p["compare"] and p["inspect"] and p["limitation"])
        self.assertEqual(len(topics), 23)
        for line in (kg.DATA / "queries.txt").read_text().splitlines():
            k, q = line.split("|")
            self.assertIn(k, [key for key, why in routes.rank(topics, q)[:3]], q)
        for q in [
            "график отпусков",
            "классические часы",
            "confidence",
            "подтверждение записи",
            "record filling cabinet",
        ]:
            self.assertFalse(routes.rank(topics, q), q)

    def test_unrelated_query_and_invalid_filters(self):
        with patch.object(kg, "graph", return_value=self.g):
            self.assertEqual(routes.find("zzyzyzzx")["routes"], [])
            with self.assertRaises(ValueError):
                routes.find(topic="missing-topic")
            with self.assertRaises(ValueError):
                routes.find("query", limit=0)

    def test_exclude_lineage(self):
        url = self.r.nodes["dataset/Computers"]["source"]
        paper = self.r.packet("shape", [])["papers_and_proposed_tests"][0]
        g = kg.graph(["M5", url, "sha256:" + paper["abstract_sha256"], "wundernn"])
        ids = {v["id"] for v in g["nodes"]}
        self.assertNotIn("dataset/Computers", ids)
        self.assertNotIn(paper["id"], ids)
        self.assertNotIn("recipe/hinges", ids)
        self.assertFalse(any(key.startswith("proposal/") and "/m5-" in key for key in ids))
        self.assertFalse(any(n.get("basis") for n in g["nodes"]))
        self.assertFalse(
            any(
                key.startswith(("solution/m5-", "program/", "call/", "observed:connectome"))
                for key in ids
            )
        )
        self.assertNotIn("title_lead", g["counts"]["kinds"])
        self.assertTrue(g["omitted"])
        self.assertFalse(routes.readings("trees", True, 3))
        self.assertEqual(
            sum(
                routes.Review(g)
                .packet("shape", [], metric="rmse", split="ordered")["development_vs_controls"][
                    "recipe/degree2"
                ]["outcomes"]
                .values()
            ),
            2,
        )

    def test_ranked_pairs_propose_tests_only(self):
        seen = set()
        contests = set()
        for topic in kg.load(kg.DATA / "topics.json"):
            for p in self.r.packet(topic, [])["proposals_from_ranked_steps"]:
                self.assertNotIn(p["id"], seen)
                seen.add(p["id"])
                contests.add(p["contest"])
                a, b = p["examples"]
                self.assertNotEqual(a["rank"], b["rank"])
                for step in (a, b):
                    self.assertTrue(step["id"].startswith("solution/" + p["contest"] + "/"))
                    self.assertTrue(step["rank_evidence"])
                self.assertEqual({e["relation"] for e in self.r.out[p["id"]]}, {"inspired_by_step"})
        self.assertEqual((len(seen), len(contests)), (23, 15))

    def test_semantic_backlink(self):
        with patch.object(kg, "graph", return_value=self.g), patch(
            "ml_system.semantic.retrieve",
            return_value=[
                dict(id="idea:ordered-categorical-statistics", score=1, requires=[], conflicts=[])
            ],
        ):
            r = routes.find("zzyzyzzx", semantic=True)
            self.assertEqual(r["routes"][0]["topic"], "trees")
            self.assertEqual(r["routes"][0]["matched"], ["via idea:ordered-categorical-statistics"])
            self.assertEqual(
                routes.find("piecewise linear", semantic=True)["routes"][0]["topic"], "shape"
            )

    def test_export_is_inert_and_exclusive(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "guide.html"
            kg.render(dict(note="</script><img src=x>"), path)
            html = path.read_text(encoding="utf-8")
            self.assertNotIn("</script><img", html)
            self.assertIn(r"\u003c/script\u003e\u003cimg", html)
            with self.assertRaises(FileExistsError):
                kg.render({}, path)
            with self.assertRaises(ValueError):
                kg.render({}, path.with_suffix(".js"))

    def test_blind_keeps_connections_closed(self):
        cli = argparse.ArgumentParser()
        cmds = cli.add_subparsers()
        scout.bind(cmds)
        knowledge.bind(cmds)
        with patch.object(kg, "graph", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                scout.main(cli.parse_args(["scout", "x", "--mode", "blind", "--connections"]))
            with self.assertRaises(ValueError):
                knowledge.main(cli.parse_args(["graph", "--sources", "--stats"]))
            with self.assertRaises(ValueError):
                knowledge.main(cli.parse_args(["graph", "--semantic"]))
        with patch.object(kg, "graph", return_value=self.g), contextlib.redirect_stdout(
            io.StringIO()
        ) as buffer:
            scout.main(cli.parse_args(["scout", "lead lag", "--connections", "--limit", "1"]))
        self.assertEqual(json.loads(buffer.getvalue())["connections"]["routes"][0]["topic"], "lag")

    def test_corruption(self):
        with patch.object(kg.seal, "sha", return_value="bad"):
            with self.assertRaisesRegex(ValueError, "Changed graph input"):
                kg.graph()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            build.volume(2020, b'<span class="paper-count">1 papers</span>')

    def test_holdout_cannot_move_knots(self):
        import pandas as pd
        import numpy as np

        d = pd.DataFrame(dict(slope=np.arange(21.0), number=[0] * 21, label=["a"] * 20 + ["b"]))
        train, test = np.arange(20), [20]
        base, extra, profile = bends.design(d, train, test)
        self.assertEqual(profile["added"], 4)
        self.assertEqual(profile["fraction"], 1.0)
        d.loc[20, "slope"] = 1e5
        after, changed, _ = bends.design(d, train, test)
        for x, y in [(base, after), (extra, changed)]:
            np.testing.assert_array_equal(x[0], y[0])
            self.assertFalse(np.array_equal(x[1], y[1]))
