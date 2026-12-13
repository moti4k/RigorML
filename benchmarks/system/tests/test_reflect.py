import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ml_system import reflect as r
from ml_system.lab_agents import novel


def original():
    return dict(family="alpha-connectome",lineage=["wunder-connectome"],artifact="a"*64,
                status="prior-exposure",metric="wp",population="development",score=.5,nodes=[
                    dict(id="past",stage="features",method="past",requires=[],evidence="ours",label="Past"),
                    dict(id="student",stage="training",method="distillation",requires=["past"],
                         evidence="experiment",label="Student")])


def references():
    return json.loads((Path(__file__).parents[2]/"campaign/connectome-references.json").read_bytes())


def study(key,family):
    return dict(id=key,family=family,metric="mean_loss",phase="confirmation",change="Swap teacher inputs",
                test="Mean of equal-weight held unit errors",control="past",falsifier="No paired improvement",
                split="Group",constraints="Training only",source="entry-49",mechanism="train-only-lookahead")


class ReflectTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def start(self):
        r.record(self.root,"seal",original())
        r.record(self.root,"reveal",references())

    def trial(self,key,family,loss):
        r.record(self.root,"register",study(key,family))
        case = self.root/(key+".npz")
        np.savez(case, unit=np.arange(20),fold=np.arange(20)%2,
                 control=np.ones(20),candidate=np.full(20,loss))
        r.measure(self.root,key,case)
        return case

    def test_graph_semantics(self):
        with self.assertRaises(ValueError):
            r.record(self.root,"reveal",references())
        self.start()
        report = r.replay(self.root)
        self.assertEqual(len(report["comparison"]),13)
        rows = [n for s in report["sources"] for n in s["nodes"]]
        self.assertEqual(len(rows),38)
        self.assertEqual(sum(r["evidence_kind"]=="secondary" for r in rows),3)
        example = next(o for o in report["comparison"] if o["source"]=="entry-49")
        self.assertEqual(example["rewired"]["training/distillation"]["reference"],["features/train-only-lookahead"])
        with self.assertRaises(ValueError):
            r.record(self.root,"register",dict(study("test","m4"),mechanism="phantom"))
        with self.assertRaises(ValueError):
            r.record(self.root,"seal",original())
        with self.assertRaises(ValueError):
            r.record(self.root,"reveal",references())
        with self.assertRaises(ValueError):
            r.record(self.root,"register",study("one","m4"),previous="stale")
        r.record(self.root,"register",study("one","m4"))
        path = self.root/"000001.event.json"
        path.write_text(path.read_text().replace("0.5","0.1"))
        with self.assertRaisesRegex(ValueError,"chain"):
            r.replay(self.root)

    def test_disjoint_confirmations_and_counterexample(self):
        self.start()
        first = self.trial("one","m4",.7)
        with self.assertRaises(ValueError):
            r.measure(self.root,"one",first)
        self.trial("two","m4-forecasting",.72)
        def cards(target="another"):
            return r.lessons(r.replay(self.root),target)
        self.assertEqual(cards()[0]["state"],"hypothesis")
        self.trial("three","m5",.65)
        self.assertEqual(cards()[0]["state"],"replicated-in-supplied-panels")
        self.trial("four","sensor",1.3)
        self.assertEqual(cards()[0]["state"],"conflicting")
        for blocked in ("sensor","m4","m5-forecasting-accuracy","wunder-connectome","alpha-connectome"):
            self.assertEqual(cards(blocked),[])

    def test_analogy_boundaries(self):
        self.start()
        trial = dict(study("one","vision"),source=None,mechanism="pixel-difference",analogy={"origin":"retina"})
        with self.assertRaises(ValueError):
            r.record(self.root,"register",trial)
        trial["analogy"].update(mapping="Pixels in a ring",where_it_breaks="Untiled vectors")
        r.record(self.root,"register",trial)
        self.assertEqual(r.lessons(r.replay(self.root),"audio")[0]["state"],"hypothesis")
        fields,_=novel({"analogy":True},("hypothesis",),"")
        self.assertIn("break_condition",fields)
        self.assertIn("ablation",fields)

    def test_wp_and_units(self):
        from benchmarks.system.connectome_grade import moments
        y = np.random.default_rng(42).normal(size=(20,15,2))
        good = moments(y,y,np.ones(y.shape[:2],bool))
        bad = moments(y,-y,np.ones(y.shape[:2],bool))
        path = self.root/"paired.npz"
        np.savez(path,control=bad,candidate=good,fold=np.arange(20)%2,unit=np.arange(20))
        self.assertAlmostEqual(r.paired(path,"wp2")["gain"],2)
        good[2,1,1] += .2
        np.savez(path,control=bad,candidate=good,fold=np.arange(20)%2,unit=np.arange(20))
        with self.assertRaises(ValueError):
            r.paired(path,"wp2")
        np.savez(path,unit=[1,1],fold=[0,0],control=[0,1],candidate=[0,0])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            r.paired(path,"rmse")

    def test_import_verified_archive(self):
        for family,total in [("otto-recommender-system",10), ("m5-forecasting-accuracy",6)]:
            refs = r.archived(family)
            self.assertEqual(len(refs),total)
            for ref in refs:
                r.check_graph(ref,reference=True)
        with self.assertRaises(ValueError):
            r.archived("unknown-source")

    def test_diagram_and_result_verification(self):
        self.start()
        p = self.trial("new","a",.8)
        state = r.replay(self.root)
        diagram = r.diagram(state)
        self.assertIn("different inputs",diagram)
        self.assertIn("secondary report",diagram)
        self.assertNotIn("https:",diagram)
        r.verify_results(state,self.root)
        p.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            r.verify_results(state,self.root)
