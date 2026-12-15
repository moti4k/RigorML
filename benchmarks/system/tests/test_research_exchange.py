"""A native control, a source trail, two revisions and strictly one audit."""

from pathlib import Path
import json
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from ml_system import fieldwork
from ml_system.auto import inquiry, lessons, research, trace, open_search
from ml_system.auto.seal import save, sha
from ml_system.semantic import complementary
from benchmarks.system.auto import research_review
from benchmarks.system.auto.risk import evaluate as risk
from benchmarks.system.auto.archive30 import components, evaluate as archive, transfer


class Research(unittest.TestCase):
    def test_domain_specific_balanced_classes(self):
        from types import SimpleNamespace

        d = SimpleNamespace(timed=False, width=10, spec=SimpleNamespace(group=None))
        stats = dict(
            numeric=64,
            effective_rank=14,
            missing_fraction=0,
            extreme_fraction=0.018,
            smallest_class_fraction=0.083,
        )
        tests = {r["mechanism"] for r in inquiry.questions(d, stats, "image")}
        self.assertIn("spatial locality", tests)
        self.assertNotIn("rare events", tests)
        self.assertNotIn("large standardized deviations", tests)
        stats["smallest_class_fraction"] = 0.01
        self.assertIn("rare events", {r["mechanism"] for r in inquiry.questions(d, stats, "image")})

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "study"
        self.data = self.base / "source.csv"
        self.card = dict(
            goal="Estimate cost for the next order",
            family="store-private",
            domain="forecast",
            purpose="research",
            data_origin="private fixture",
            known_at="before purchase",
            unit="product-day",
            failure_cost="foregone sale",
            seconds=90,
            trials=3,
            contract=dict(
                task="regression", time="day", target="target", metric="rmse", split="time", gap=1
            ),
        )
        rng = np.random.default_rng(42)
        x = rng.normal(size=600)
        self.frame = pd.DataFrame(dict(day=np.arange(600), x=x, target=2 * x + rng.normal(size=600) * 0.5))
        self.frame.to_csv(self.data, index=False)
        out = self.base / "exchange"
        open_search.export(out, self.data, self.card)
        query = pd.read_csv(out / "query.csv")
        code = self.base / "code.py"
        code.write_text("raise AssertionError('Do not execute the given source')")
        self.entries = []
        for i, k in enumerate(["first", "second", "third"]):
            path = self.base / (k + ".csv")
            query[["token"]].assign(prediction=query.x * i).to_csv(path, index=False)
            self.entries.append((k, code, path))
        self.ideas = dict(
            second=dict(strategy="custom", change="use a cost proxy", reject="no gain in RMSE")
        )
        self.more = dict(
            **self.ideas,
            third=dict(
                strategy="principles", change="double exposure", response="underfit", reject="no reduction"
            ),
        )

    def start(self, **params):
        return research.start(self.root, self.data, self.card, self.entries[0], **params)["receipt"]

    def first(self, head):
        return research.develop(self.root, self.data, head, self.entries[:2], self.ideas)

    def test_two_rounds_and_replay(self):
        with (
            patch("ml_system.auto.inquiry.lookup", side_effect=AssertionError),
            patch("ml_system.auto.inquiry.complementary", side_effect=AssertionError),
        ):
            ticket = self.start(mode="blind")
            first = self.first(ticket)
        self.assertEqual(first["selected"], "second")
        self.assertNotIn("audit", first)
        review = first["errors"]["data_review"]
        self.assertEqual(review["boundary"], "blind")
        self.assertIsNone(review["hypothesis"])
        self.assertIsNone(review["follow_up"])
        with self.assertRaises(ValueError):
            self.first(ticket)
        with self.assertRaisesRegex(ValueError, "earlier"):
            research.develop(
                self.root,
                self.data,
                first["receipt"],
                self.entries,
                {**self.more, "second": dict(self.ideas["second"], change="different")},
            )
        second = research.develop(self.root, self.data, first["receipt"], self.entries, self.more)
        self.assertEqual(second["remaining"], 0)
        final = research.audit(self.root, self.data, second["receipt"], self.entries)
        self.assertEqual(final["selected"], "third")
        self.assertEqual(final, research.audit(self.root, self.data, second["receipt"], self.entries))
        self.assertGreater(final["comparison"]["ci95"][0], 0)
        with self.assertRaisesRegex(ValueError, "Audit already opened"):
            self.first(second["receipt"])
        prior = (self.root / "final.json", final["report"])
        card = dict(self.card, family="other")
        self.assertGreater(lessons.summarize([prior], card, [], "other")[0]["priority"], 0)
        for group, c, source in [
            ([prior], self.card, "other"),
            ([prior], card, sha(self.data)),
            ([prior, prior], card, "other"),
        ]:
            with self.assertRaises(ValueError):
                lessons.summarize(group, c, [], source)
        (self.root / "round-000001" / "summary.json").write_text("{}")
        with self.assertRaises(ValueError):
            research.audit(self.root, self.data, second["receipt"], self.entries)

    def test_no_audit_feedback(self):
        ticket = self.start(mode="blind")
        a = self.first(ticket)
        d = open_search.design(self.data, self.card)
        self.frame.loc[d.audit, "target"] += 100
        self.frame.to_csv(self.data, index=False)
        self.root = self.base / "another"
        b = self.first(self.start(mode="blind"))
        for k in ("check", "errors", "selected"):
            self.assertEqual(a[k], b[k])

    def test_disallow_replacement_and_concurrent_writers(self):
        ticket = self.start(mode="blind")
        db = sqlite3.connect(self.root / ".writer.sqlite")
        try:
            db.execute("BEGIN IMMEDIATE")
            with self.assertRaisesRegex(ValueError, "busy"):
                self.first(ticket)
        finally:
            db.close()
        self.entries[0][1].write_text("different code")
        with self.assertRaisesRegex(ValueError, "Changed independent"):
            self.first(ticket)
        self.assertFalse(any(self.root.glob("round-*")))

    def test_leads_require_review_and_exclusions(self):
        query = "public retail forecasting"
        with patch(
            "ml_system.auto.inquiry.lookup",
            return_value={"github": dict(status="unreviewed", items=[dict(id="lead")])},
        ) as network:
            with self.assertRaises(ValueError):
                self.start(mode="offline", topic=query)
            network.assert_not_called()
            head = self.start(mode="open", topic=query)
            network.assert_called_once_with(query)
        self.ideas["second"]["sources"] = ["lead"]
        with self.assertRaisesRegex(ValueError, "evidence"):
            self.first(head)
        folder = self.base / "field"
        fieldwork.start(folder, fieldwork.plan(query))
        row = dict(
            channel="papers",
            status="counter",
            origin="other",
            url="https://example.org/study",
            finding="A shrinkage control failed.",
            limit="small sample",
            test="Compare a fixed scale",
            locator="Table 1",
        )
        fieldwork.record(folder, row)
        proof = (folder, fieldwork.audit(folder)["digest"])
        with self.assertRaises(ValueError):
            inquiry.review(proof, "open", ["other"])
        self.ideas["second"]["sources"] = ["read:" + fieldwork.checksum(row)]
        first = research.develop(self.root, self.data, head, self.entries[:2], self.ideas, field=proof)
        self.assertEqual(first["review"]["readings"][0]["status"], "counter")
        with self.assertRaises(ValueError):
            inquiry.review(proof, "blind", [])

    def test_outage_and_privacy_boundary(self):
        with (
            patch.object(inquiry.literature, "discover", side_effect=TimeoutError),
            patch.object(inquiry, "_repositories", return_value={"results": []}),
        ):
            state = inquiry.lookup("unseen demand")
            self.assertEqual(state["crossref"]["status"], "unavailable")
            self.assertEqual(state["github"]["status"], "empty")
            with self.assertRaises(ValueError):
                inquiry.lookup("https://example.org/?token=test")

    def test_negative_and_uncertain_history(self):
        cases = []
        for name, ci in [("a", [-0.2, -0.01]), ("b", [-0.01, 0.2])]:
            path = self.base / (name + ".json")
            audit = dict(
                family=name,
                metric="rmse",
                control="a",
                selected="b",
                comparisons=[dict(control="a", candidate="b", ci95=ci)],
            )
            cases.append(
                (
                    path,
                    save(
                        path,
                        dict(
                            schema="rigorml.research.audit/1",
                            data=name,
                            domain="forecast",
                            audit=audit,
                            ideas={"b": {"strategy": "novel"}},
                        ),
                    ),
                )
            )
        self.assertEqual(lessons.summarize(cases, self.card, [], "d")[0]["priority"], -1 / 3)
        self.assertEqual(lessons.summarize(cases[1:], self.card, [], "d")[0]["priority"], 0)
        with self.assertRaises(ValueError):
            self.start(mode="blind", prior=cases)


class Evidence(unittest.TestCase):
    def test_replay_panels(self):
        summary = risk.verify()
        self.assertEqual(len(summary["losses"]), 11)
        self.assertGreater(
            summary["losses"][summary["selected"]]["later"], summary["losses"]["independent"]["later"]
        )
        panel = research_review.show()
        result = archive.compare(research_review.read("archive30/results"))
        for name, arm in result.items():
            self.assertAlmostEqual(panel["models"][name]["score"], arm["accuracy"])
            self.assertEqual(arm["failures"], 0)
            self.assertEqual(arm["families"], 23)
            self.assertEqual(sum(arm[k] for k in ("wins", "ties", "losses")), 30)
        self.assertEqual(result["evidence"]["wins"], 16)
        self.assertGreater(panel["weekly"]["asymmetric"][1], panel["weekly"]["multi"][1])

    def test_component_controls(self):
        rows = research_review.read("archive30/controls")
        actual = components.compare(rows)
        expected = json.loads((archive.ROOT / "deltas.json").read_bytes())
        self.assertEqual(len(actual), 4)
        for key, arm in actual.items():
            for field, value in arm.items():
                np.testing.assert_allclose(value, expected[key][field], atol=1e-12, rtol=0)
            self.assertEqual(arm["wins"] + arm["ties"] + arm["losses"], 30)
        self.assertEqual(actual["repeat_levels"]["wins"], 13)
        self.assertEqual(actual["repeat_levels"]["losses"], 9)
        self.assertLess(actual["no_raw_kernel"]["full_minus_control"], 0)
        rows.pop("Herring")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            components.compare(rows)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            components.variants("unreviewed")
        key = "observed:waveform-levels-vs-increments"
        self.assertEqual(trace.graph(keys=[key])["counts"]["methods"], 1)
        for alias in ("ucr", "Herring", "CricketY", "MiddlePhalanxTW"):
            with self.assertRaisesRegex(ValueError, "excluded"):
                trace.graph([alias], [key])

    def test_fixed_follow_up(self):
        rows = research_review.read("archive30/later")
        result = transfer.compare(rows)
        expected = json.loads((archive.ROOT / "later-summary.json").read_bytes())
        for arm, data in result.items():
            for field, score in data.items():
                np.testing.assert_allclose(score, expected[arm][field], atol=1e-12, rtol=0)
        self.assertLess(result["repeat_levels"]["full_delta"], 0)
        key = "observed:waveform-levels-vs-increments"
        graph = trace.graph(keys=[key])
        self.assertEqual(graph["counts"]["verified_local_reports"], 2)
        edges = {e["relation"]: e for e in graph["edges"]}
        self.assertGreater(edges["improved"]["delta"], 0)
        self.assertLess(edges["retested"]["delta"], 0)
        self.assertEqual(edges["retested"]["decision"], "unconfirmed_transfer")
        with self.assertRaisesRegex(ValueError, "excluded"):
            trace.graph(["SwedishLeaf"], [key])
        rows["Worms"]["runs"].pop("plain")
        with self.assertRaisesRegex(ValueError, "policy changed"):
            transfer.compare(rows)

    def test_signed_comparisons_and_exclusion(self):
        g = trace.graph()
        keys = {n["id"] for n in g["nodes"]}
        self.assertTrue(all(k in keys for e in g["edges"] for k in (e["target"], e["source"])))
        self.assertGreater(g["counts"]["relations"]["regressed"], 0)
        example = "observed:weekly-risk-downside"
        self.assertTrue(any(e["relation"] == "regressed" for e in trace.graph(keys=[example])["edges"]))
        for alias, key in [
            ("coinmetrics", example),
            ("wundernn", "observed:connectome-causal-distillation"),
        ]:
            with self.assertRaises(ValueError):
                trace.graph([alias], [key])
        with patch("ml_system.auto.trace.sha", return_value="bad"):
            with self.assertRaisesRegex(ValueError, "Changed evidence"):
                trace.graph(keys=[example])

    def test_search_does_not_replace_core(self):
        hits = complementary("forecast volatility asymmetry", limit=4)
        self.assertTrue(any("core" in r["positions"] for r in hits))
        self.assertTrue(any(r["id"].startswith("observed:weekly-risk") for r in hits))
        old = complementary("forecast volatility asymmetry", exclude=["coinmetrics"], limit=4)
        self.assertFalse(any(r["id"].startswith("observed:weekly-risk") for r in old))
