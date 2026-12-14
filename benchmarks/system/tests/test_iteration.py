"""Regression checks for longer search, provenance, research and market event clocks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse
from benchmarks.release import iteration
from ml_system import advisor, endurance as e, fieldwork as f, lineage, passive, progress, specialist


class Private(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name) / "study"


class Repeated(Private):
    def setUp(self):
        super().setUp()
        self.x = np.random.default_rng(42).normal(size=(42, 16)).astype("f")
        self.y = (self.x[:, 0] > 0).astype(int)

    def test_resume_and_changed_history(self):
        e.train(self.x, self.y, self.root, 3, 2, input_id="same")
        second = e.train(self.x, self.y, self.root, 3, 8, input_id="same")
        fresh = e.train(self.x, self.y, self.root.parent/"other", 3, 8, input_id="same")
        self.assertEqual(second, fresh)
        for seed, src in ((5,"same"), (3,"different")):
            with self.assertRaises(ValueError):
                e.train(self.x, self.y, self.root, seed, 8, input_id=src)
        path = self.root / "round-02.json"
        r = json.loads(path.read_text())
        r["oof"][0] += .2
        path.write_text(json.dumps(r))
        with self.assertRaisesRegex(ValueError, "history"):
            e.train(self.x, self.y, self.root, 3, 8, input_id="same")

    def test_audit_finds_collapsed_feature_budgets(self):
        study = e.train(self.x, self.y, self.root, 3, 6, input_id="same")
        audit = progress.inspect(self.root, study["digest"])
        self.assertIsNotNone(audit["next_trial"]["same_effective_recipe_as"])
        extended = e.train(self.x, self.y, self.root, 3, 8, input_id="same")
        audit = progress.inspect(self.root, extended["digest"])
        self.assertEqual(audit["distinct_effective_recipes"], 6)
        self.assertLessEqual(audit["distinct_margins"], 6)
        self.assertEqual(audit["generic_selected"], extended["history"][-1]["selected"])
        with self.assertRaisesRegex(ValueError, "receipt"):
            progress.inspect(self.root, study["digest"])
        (self.root / "round-07.json").unlink()
        with self.assertRaisesRegex(ValueError,"altered"):
            progress.inspect(self.root)

    def test_matching_weights_only_input_data_in_fit(self):
        a,b = e.columns(self.x[:32], self.y[:32], self.x[32:], 9)
        c,d = e.columns(sparse.csr_matrix(self.x[:32]), self.y[:32],
                        sparse.csr_matrix(self.x[32:] + 3), 9)
        np.testing.assert_allclose(a, c, atol=1e-6)
        circuits = [e.Circuit(mode, 3).fit(a) for mode in ("project","diffuse","inhibit","both")]
        for m in circuits:
            np.testing.assert_equal(m.w, circuits[0].w)
            np.testing.assert_equal(m.adj, circuits[0].adj)
            np.testing.assert_allclose(m.transform(b[:1]), m.transform(np.vstack([b[:1],d]))[:1], atol=1e-6)
            np.testing.assert_equal(m.transform(b)[:, :9], b)

    def test_no_overwrite_or_unbounded_search(self):
        for size in (0, 17):
            with self.assertRaises(ValueError):
                e.train(self.x, self.y, self.root, 42, size)
        f.start(self.root, f.plan("example"))
        with self.assertRaises(FileExistsError):
            e.lock(self.root/"plan.json", {})

    def test_preserve_perfect_specialist_and_reuse(self):
        def oracle(x, y, z):
            return np.sign(z[:,0])
        with patch.object(specialist, "specialist", side_effect=oracle) as model:
            specialist.study(self.x, self.y, self.root, 1, 2, "demo")
            r = specialist.study(self.x, self.y, self.root, 1, 4, "demo")
            self.assertEqual(model.call_count, 3)
        self.assertEqual([o["selected"] for o in r["path"]], [0]*4)
        p = self.root/"specialist.json"
        data = json.loads(p.read_bytes())
        data["values"][0] += 1
        p.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "control"):
            specialist.study(self.x, self.y, self.root, 1, 2, "demo")

    def test_filter_known_family_and_repeat_source(self):
        history = advisor.archive()
        self.assertEqual(len(history), 64)
        query = next(r for r in history if r["kind"] == "table")
        same = dict(query, features=[0]*7, source="other")
        copy = dict(query, features=[1]*7, family="different")
        alt = dict(query, family="alt", source="alt")
        self.assertEqual(advisor.recommend(history,query),advisor.recommend(
            history+[same,copy,alt,*history],query))
        self.assertEqual(advisor.recommend([same],query)["first"], "linear")

    def test_private_lessons_detect_changes(self):
        self.root.mkdir()
        (self.root/"a.json").write_text(json.dumps(dict(study={},digest="bad")))
        with self.assertRaisesRegex(ValueError,"lesson"):
            advisor.memory(self.root)

    def test_distinguish_reorder_and_replacement(self):
        a = dict(order=["linear","forest"],final=["linear"],score=.7,
                 prediction=np.array([1.,2.]),base=np.zeros(2))
        delta = lineage.changes(a, dict(a,order=a["order"][::-1]))
        self.assertEqual([k for k,v in delta.items() if v],["order"])
        with self.assertRaisesRegex(ValueError, "controls"):
            lineage.changes(a,dict(a,base=np.ones(2)))


class Reading(Private):
    def test_empty_ledger_then_tail_loss(self):
        f.start(self.root, f.plan("waveforms", "thin", "series"))
        baseline = f.audit(self.root)
        self.assertFalse(baseline["ready_for_review"])
        self.assertEqual(len(baseline["unvisited"]),10)
        row = dict(channel="social", status="blocked",finding="Requires an account")
        f.record(self.root,row)
        with self.assertRaises(ValueError):
            f.record(self.root,row)
        head = f.audit(self.root)["digest"]
        (self.root/"source-00001.json").unlink()
        with self.assertRaisesRegex(ValueError,"receipt"):
            f.audit(self.root,head)

    def test_blind_and_social(self):
        spec = f.plan("blind test",mode="blind")
        self.assertFalse(any(c["queries"] for c in spec["channels"].values()))
        row = dict(channel="social", status="primary", url="https://example.org/a", origin="lab",
                   locator="1", test="test", limit="time", finding="claim")
        for plan, r in [(spec,dict(row,status="lead")), (f.plan("open"), row),
                        (f.plan("open"), dict(row,channel="code",url="https://private:word@example.org"))]:
            with self.assertRaises(ValueError):
                f.validate(plan, r)

    def test_reader_digest_and_origin(self):
        p = iteration.DATA / "reading"
        audit = f.audit(p)
        self.assertEqual(audit["coverage"]["social"],["empty"])
        self.assertEqual(audit["records"],21)
        self.assertTrue(audit["ready_for_review"])


class Clocks(unittest.TestCase):
    def setUp(self):
        self.quotes = [(i,.3,.4,10.,12.,True) for i in range(30000,34501,250)]

    def test_touch_does_not_clear_queue(self):
        early = [(30250,30250,.3,11.),(30400,30100,.3,20.),(30600,30600,.3,10.5)]
        info, rows = passive.probe(self.quotes,early,0)
        self.assertEqual([info[k] for k in ("at_risk","touched","partial","depleted")],[1,1,1,0])
        info, more = passive.probe(self.quotes,early+[(31000,31000,.3,.5)],0)
        self.assertEqual(info["depleted"],1)
        self.assertEqual(rows[0][0],more[0][0])
        self.assertAlmostEqual(more[0][2],.05)

    def test_censoring_even_when_a_trade_clears(self):
        info, rows = passive.probe(self.quotes[:2]+self.quotes[7:],[(30260,30260,.3,11)],0)
        self.assertEqual(info["censored"],1)
        self.assertFalse(rows)
        with self.assertRaises(ValueError):
            passive.probe(self.quotes[::-1],[],0)

    def test_late_and_unrelated_events(self):
        base = dict(timestamp=30000,market="m",event_type="book",asset_id="a",bids=[],asks=[])
        trade = dict(base, timestamp=29000,event_type="last_trade_price",price=.2,size=1,side="SELL")
        _,prints,late=passive.records(map(json.dumps,[base,trade,dict(trade,asset_id="b")]),0)
        self.assertEqual(late,2)
        self.assertEqual(prints,[(30000,29000,.2,1.)])


class Audit(unittest.TestCase):
    def test_verified_curves(self):
        report = iteration.build()
        self.assertEqual(len(report["tabular"]["seeds"]),12)
        self.assertEqual(len(report["series"]["seeds"]),15)
        self.assertEqual([round(x*100,2) for x in report["tabular"]["macro"]["guarded"]],
                         [84.84,86.15,87.43,87.81])
        m=report["series"]["macro"]
        self.assertGreater(m["selected_all"][2],m["selected_all"][3])
        self.assertLess(m["selected_distinct"][3],m["selected_all"][3])
        self.assertEqual(sum(r["changes"]["score"] for r in report["trace"]),3)
        self.assertEqual(report["routing"]["all"]["versus_fixed"],[7,22,7])
        self.assertEqual(report["queue"]["250"]["grade"]["events"],27)
        self.assertNotIn("__RESULTS__",iteration.render())
