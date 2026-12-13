import json
from pathlib import Path
import unittest
from unittest.mock import patch

from benchmarks.system.readall_pilot import grading
from ml_system import lab, lab_agents, readall
from ml_system.recipes import BANK


class FullReaderTest(unittest.TestCase):
    def test_published_ballots(self):
        files = sorted((Path(__file__).parents[1]/"readers").glob("*.json"))
        self.assertEqual(len(files),4)
        evidence = {}
        for file in files:
            obj = json.loads(file.read_bytes())
            stats = grading(obj)
            evidence[obj["form"],obj["seed"]] = (stats["hit1"],stats["hit5"],stats["correct_abstentions"])
            self.assertEqual(obj["audit"]["events"]["unexpected_item_types"],[])
        self.assertEqual(evidence,{("ru",113):(46,50,10), ("ru",419):(45,50,10),
                                   ("paraphrase",113):(47,50,10), ("direct",113):(50,50,10)})

    def test_blind_request(self):
        rows = readall.inventory(["m5"])
        self.assertNotIn("idea:calendar-release-join", {r["id"] for r in rows})
        def reader(packet, instruction, fields, **kw):
            self.assertEqual(len(packet["cards"]),len(rows))
            self.assertNotIn("expected",packet)
            return {k:"1" if packet["queries"][k] == "yes" else "-" for k in fields}, {}
        obj = readall.review(["no","yes","no"],exclude=["m5"],reader=reader)
        self.assertEqual(obj["choices"],[[],[rows[0]["id"]],[]])
        for value in ("0","-1","1,1","1,2,3,4,5,6","999999","run this"):
            with self.assertRaises(ValueError):
                readall.decode({"item0":value},rows,[0])

    def test_research_branch_only(self):
        profile = dict(rows=80, traits=["time-order"], metric="rmse", split="time", task="regression",
                       family="devices",observations=[])
        def reader(packet, instruction, fields, **kw):
            self.assertEqual(kw["model"],"designated-reader")
            return {k:"1" for k in fields}, {"tag":"only-b"}
        with patch.object(lab_agents,"codex",side_effect=reader), patch("ml_system.semantic.retrieve",side_effect=AssertionError):
            pair = lab_agents.packets("test",profile,{"hist_ordinal":BANK[2]}, {}, [],
                                      full_reader=True,reader_model="designated-reader")
        self.assertNotIn("only-b",json.dumps(pair["a"]))
        self.assertEqual(pair["b"]["reader_audit"]["audit"]["tag"],"only-b")
        self.assertEqual(len(pair["b"]["evidence"]),1)
        for opts in (dict(engine="offline"), dict(engine="codex",branches="a"),
                     dict(engine="author",neural={"encoder":"/none"})):
            with self.assertRaisesRegex(ValueError,"Full review"):
                lab.begin(None,None,None,family="test",full_reader=True,**opts)
