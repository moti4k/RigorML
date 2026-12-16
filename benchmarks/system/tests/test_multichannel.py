"""Audit published choices and guard against dropping difficult tasks."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from ml_system.auto import trace
from benchmarks.system.auto.multichannel import audit, study


class Multichannel(unittest.TestCase):
    def test_primary(self):
        results = json.loads((study.ROOT / "results.json").read_bytes())
        self.assertEqual(
            audit.summarize(results),
            json.loads((study.ROOT / "summary.json").read_bytes()),
        )
        check = audit.summarize(results)["guide_switch"]
        self.assertEqual([check[k] for k in ("wins", "ties", "losses")], [4, 6, 0])
        for faulty in ("n", "cost", "digest", "failure", "receipt", "panel"):
            invalid = copy.deepcopy(results)
            entry = invalid["tasks"][study.NAMES[0]]
            r = entry["runs"]["plain"]
            if faulty == "n":
                entry["n"] = 0
            elif faulty == "cost":
                r["inner_cpu"] = -1
            elif faulty == "digest":
                r["digest"] = "ab"
            elif faulty == "failure":
                r["failure"] = "timeout"
            elif faulty == "receipt":
                invalid["receipt"] = "changed"
            else:
                invalid["tasks"].pop(study.NAMES[-1])
            with self.assertRaises(ValueError):
                audit.summarize(invalid)

    def test_repeat(self):
        out = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "benchmarks.system.auto.multichannel.audit",
                "--repeat",
            ],
            cwd=Path(__file__).resolve().parents[3],
        )
        self.assertEqual(
            json.loads(out), json.loads((study.ROOT / "summary2.json").read_bytes())
        )
        self.assertEqual(json.loads(out)["guide_switch"]["interval"][0], 0)
        self.assertLess(json.loads(out)["minimal"]["delta"], 0)

    def test_decision(self):
        folds = [
            dict(
                truth=[0, 0, 0, 1],
                runs={k: dict(prediction=[0, 0, 0, 1]) for k in study.ARMS},
            )
        ]
        self.assertEqual(study.decide(folds)["selected"]["joint"], "plain")
        folds[0]["runs"]["plain"]["prediction"] = [1, 1, 1, 1]
        self.assertEqual(study.decide(folds)["selected"]["joint"], "minimal")
        folds[0]["runs"]["minimal"] = {"failure": "timeout"}
        self.assertEqual(study.decide(folds)["selected"]["joint"], "moments")
        folds[0]["runs"]["plain"] = {"failure": "timeout"}
        self.assertEqual(study.decide(folds)["selected"]["joint"], "plain")
        self.assertFalse(study.paired(np.array([0, 1]), np.array([1, 1]))["eligible"])

    def test_retrieval_scope(self):
        key = "observed:paired-accuracy-switch"
        graph = trace.graph(keys=[key])
        self.assertEqual(graph["counts"]["verified_local_reports"], 2)
        self.assertEqual(
            next(
                edge["decision"]
                for edge in graph["edges"]
                if edge["relation"] == "retested"
            ),
            "unconfirmed_transfer",
        )
        for task in ("Heartbeat", "NATOPS", "UEA"):
            with self.assertRaisesRegex(ValueError, "excluded"):
                trace.graph([task], [key])

    def test_strict_boundary(self):
        frozen = json.loads((study.ROOT / "frozen.json").read_bytes())
        changed = [
            name
            for name, t in frozen["tasks"].items()
            if audit.strict_choices(t) != t["selected"]
        ]
        self.assertEqual(changed, ["ERing"])
        from ml_system.auto.paired_oof import clears_threshold

        self.assertFalse(clears_threshold(1, 0))
        self.assertFalse(clears_threshold(3, 1))
        self.assertTrue(clears_threshold(4, 1))
        self.assertFalse(clears_threshold(0, 4))
        r = json.loads((study.ROOT / "results.json").read_bytes())
        self.assertEqual(
            audit.summarize(r, exact=True),
            json.loads((study.ROOT / "strict.json").read_bytes()),
        )
        self.assertEqual(audit.summarize(r, exact=True)["guide_switch"]["wins"], 3)
        check = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "benchmarks.system.auto.multichannel.audit",
                "--repeat",
                "--exact",
            ],
            cwd=Path(__file__).resolve().parents[3],
        )
        self.assertEqual(
            json.loads(check), json.loads((study.ROOT / "strict2.json").read_bytes())
        )
