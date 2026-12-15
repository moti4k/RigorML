"""Coverage for priority, leakage boundaries and both frozen experimental panels."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_system.idea_challenge import compare, decide
from ml_system.idea_memory import ZERO, ledger, summarize, verdict, TOKEN
from ml_system.idea_sources import records, prior, report_sign
from ml_system.idea_queue import queue
from ml_system.ideas import command


BASE = Path(__file__).resolve().parents[1]
DEMO = BASE.parents[1] / "examples/ideas"


def load(name):
    return json.loads((DEMO / f"{name}.json").read_text())


Q, DATA = load("context"), load("lessons")
TEXT = "numeric classification minority examples"


class MemoryTest(unittest.TestCase):
    def test_examples_transfer_only_when_compatible(self):
        self.assertEqual(list(map(verdict, DATA)), [0, -1, 1])
        moves = summarize(Q, DATA)
        self.assertGreater(moves["proposed:forest"]["adjustment"], 0)
        self.assertLess(moves["proposed:near"]["adjustment"], 0)
        self.assertEqual(moves["proposed:shrink"]["adjustment"], 0)
        for key in ("metric", "domain", "baseline"):
            self.assertFalse(summarize(dict(Q, **{key: "different"}), DATA))
        self.assertFalse(summarize(Q, DATA, ["kaggle:churn"]))
        self.assertFalse(summarize(dict(Q, traits={"new": .9}), DATA))
        self.assertFalse(summarize(Q, DATA, ["https://www.kaggle.com/competitions/churn/discussion/33"]))

    def test_neutral_records_leave_score_unchanged(self):
        r = DATA[-1]
        a = dict(r, candidate=.2, control=.1, margin=.02, half_width=.08)
        self.assertEqual(verdict(a), 0)
        self.assertEqual(verdict(dict(a, direction="min", candidate=.3)), -1)
        original = summarize(Q, [r])[r["method"]]["adjustment"]
        for extras in [[r]*5, [a]*50]:
            self.assertEqual(summarize(Q, [r, *extras])[r["method"]]["adjustment"], original)
        opposite = dict(r, candidate=r["control"], control=r["candidate"])
        self.assertEqual(summarize(Q, [r, opposite])[r["method"]]["adjustment"], 0.)

    def test_admission(self):
        for bad in [dict(panel="public"), dict(split_sha256="random"), dict(half_width=-.01),
                    dict(control=float("nan")), dict(candidate=True), dict(margin=-1), dict(extra=1)]:
            with self.assertRaises(ValueError):
                verdict(dict(DATA[0], **bad))

    def test_ledger_atomic_batch_integrity_and_suffix_loss(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "private"
            _, first = ledger(p, append=DATA[:1], expected=ZERO)
            raw = p.read_bytes()
            for batch in [DATA, [DATA[1], DATA[1]], [DATA[1], dict(DATA[2], candidate=None)]]:
                with self.assertRaises(ValueError):
                    ledger(p, append=batch)
                self.assertEqual(p.read_bytes(), raw)
            _, head = ledger(p, append=DATA[1:], expected=first)
            self.assertEqual(ledger(p, expected=head)[0], DATA)
            p.write_text(p.read_text().replace("shrink", "other"))
            with self.assertRaises(ValueError):
                ledger(p)
            p.write_bytes(raw)
            with self.assertRaises(ValueError):
                ledger(p, expected=head)

    def test_automatic_feedback_is_derived_from_paired_rows(self):
        with tempfile.TemporaryDirectory() as d:
            f, mem = Path(d)/"oof.csv", Path(d)/"journal"
            f.write_text("unit,fold,label,original,proposal\n"+"".join(
                f"{i},{i%3},{i%2},0,{i%2}\n" for i in range(60)))
            args = Namespace(action="compare", oof=f, margin=.005, family="test", method="proposed:forest",
                             context=DEMO/"context.json", memory=mem, expect=ZERO, independent_rows=False)
            with self.assertRaises(ValueError):
                command(args)
            args.independent_rows = True
            r = command(args)
            self.assertTrue(r["replace"])
            self.assertEqual(r["movement"], "up")
            self.assertEqual(ledger(mem, expected=r["memory_head"])[0][0]["candidate"], 1.)
            with self.assertRaises(ValueError):
                command(args)

    def test_weak_or_misaligned_challenge(self):
        self.assertFalse(decide(.5, .505, [.01]*3, .005))
        self.assertFalse(decide(.5, .6, [-.1, 0., .4], .005))
        y = [0, 1]*3
        for ids, folds, preds in [([1]*6, [0,0,1,1,2,2], y), (range(6), y, y),
                                  (range(6), [0,0,1,1,2,2], [4]*6), (range(6), y, [0])]:
            with self.assertRaises(ValueError):
                compare(ids, folds, y, y, preds)


class QueueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.all = list(records())

    def test_population_and_sources(self):
        self.assertEqual(len(self.all), 7276)
        self.assertEqual(sum(r["kind"] == "measurement" for r in self.all), 26)
        self.assertEqual(sum(r["kind"] == "author-report" for r in self.all), 63)
        self.assertEqual(len({r["method"] for r in self.all}), 823)
        self.assertEqual(len({r["id"] for r in self.all}), len(self.all))
        for r in self.all:
            self.assertTrue(TOKEN.fullmatch(r["method"]))
            if r["kind"] == "notebook":
                self.assertIn("scriptcontent", r["source"])
                self.assertNotIn("placement", r)
                self.assertLessEqual(prior(r), .025)
        self.assertEqual(report_sign(["better", "no reported gain"]), 0)
        self.assertEqual(report_sign(["worse", "better"]), 0)
        self.assertEqual(report_sign(["worse"]), -1)
        self.assertEqual(prior(dict(placement=1, kind="mention", caution=True)), 0)
        self.assertEqual(prior(dict(placement=1, kind="author-report")), 0)

    def test_fresh_never_reads_or_leaks_and_evidence_has_no_ranks(self):
        with patch("ml_system.idea_queue.records", side_effect=AssertionError):
            self.assertEqual(set(queue(TEXT, mode="fresh")), {"mode", "schema", "instruction", "brief"})
        reader = queue("classification trees", mode="evidence", library=self.all[:800],
                       history=DATA, proposals=load("proposals"))
        self.assertTrue(reader["items"])
        for r in reader["items"]:
            self.assertFalse(set(r) & {"test", "placement", "author_ranks", "position", "score", "local", "components"})
            self.assertNotEqual(r["kind"], "proposal")

    def test_exclude_before_fit_and_unknown_prerequisites(self):
        candidates = [dict(id="x", method="hidden", title="classification", terms="", text=TEXT, family="churn",
                           stage="model", kind="reviewed", requires=["calendar"])]
        for opts in [dict(exclude=["churn"]), dict(missing=["calendar"])]:
            self.assertEqual(queue(TEXT, library=candidates, **opts)["counts"]["eligible"], 0)
        self.assertEqual(queue(TEXT, library=candidates)["items"][0]["verify"], ["calendar"])
        self.assertFalse(queue(TEXT, library=[], exclude=["churn"],
                               proposals=[dict(load("proposals")[0], sources=["churn"])])["items"])
        with self.assertRaises(ValueError):
            queue(TEXT, library=[], proposals=[dict(load("proposals")[0], placement=1)])

    def test_numeric_target_keeps_classifier_as_an_analogy(self):
        item = dict(id="x", method="logistic", family="c", stage="model", kind="mention",
                    terms="logistic", title="Regression baseline", text="model")
        held = queue("RMSE regression", target="auto", library=[item])
        self.assertEqual(held["items"], [])
        self.assertEqual(held["analogies"][0]["id"], "x")
        self.assertTrue(queue("logistic regression for classification", target="auto", library=[item])["items"])
        self.assertTrue(queue("RMSE regression", target="any", library=[item])["items"])

    def test_order_and_exploration_slot(self):
        lead = dict(title=TEXT, family="some", terms="", kind="mention", text=TEXT, stage="m")
        refs = [dict(lead, id=str(j), method=f"k{j}", family=f"family{j}", placement=10-j) for j in range(5)]
        self.assertEqual(queue(TEXT, library=refs)["items"][0]["method"], "k4")
        self.assertEqual(queue(TEXT, library=refs, reputation=False)["items"][0]["method"], "k0")
        with_proposals = queue(TEXT, library=refs, proposals=load("proposals"), limit=3)
        self.assertTrue(any(r["kind"] == "proposal" for r in with_proposals["items"]))
        general = dict(library=refs, proposals=load("proposals"), mode="all", query=Q)
        before, after = [{r["method"]: r["score"] for r in queue(TEXT, history=h, **general)["items"]}
                         for h in ([], DATA)]
        self.assertEqual(before["proposed:shrink"], after["proposed:shrink"])
        self.assertGreater(before["proposed:near"], after["proposed:near"])
        self.assertLess(before["proposed:forest"], after["proposed:forest"])


class ReceiptsTest(unittest.TestCase):
    def test_replay_without_network(self):
        import sys
        from benchmarks.system.idea_recall import stats, tasks
        from ml_system.idea_portfolio import recommend
        with patch.object(sys, "path", [str(BASE), *sys.path]):
            import priority_report as first
            import challenge_report as second
            import reader_trial as third
            row = third.summary()
            for arm, expected in third.read("results")["mean"].items():
                self.assertAlmostEqual(row["mean"][arm], expected, places=12)
            for pair, r in third.read("results")["pairs"].items():
                for label in ("wins", "ties", "losses"):
                    self.assertEqual(row["pairs"][pair][label], r[label])
            for mode in ("rank_auto", "evidence_auto"):
                for r in third.read(mode).values():
                    self.assertNotIn("logistic", {item["method"] for item in r["reading"]})
            self.assertEqual(first.read("order"), {k: recommend(v) for k, v in first.read("profiles").items()})
            self.assertEqual(first.summarize(first.read("grade")), first.read("results"))
            self.assertEqual(second.report(), second.get("comparison"))
            source = first.read("recall")
            panels = tasks()[0]
            self.assertEqual(set(panels), set(source["queries"]))
            self.assertEqual(stats(source["queries"]), source["summary"])
            for slug, row in source["queries"].items():
                self.assertEqual(panels[slug][1], row["targets"])
