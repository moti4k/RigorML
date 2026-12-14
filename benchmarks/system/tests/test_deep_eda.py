"""Data boundaries, positive and negative controls and public release evidence."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from unittest.mock import patch
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from benchmarks.system.deep15_controls import CASES, SEEDS, fixture
from benchmarks.system.deep15_run import dataset, decision, read, summary
from ml_system.deep_eda.checks import holm
from ml_system.deep_eda.design import Contract, Design
from ml_system.deep_eda.encoding import Encoding
from ml_system.deep_eda.engine import analyze
from ml_system.deep_eda.signals import EventClock
from ml_system.deep_eda.view import render
from ml_system.eda import demonstration, load_csv, publish, verify
from ml_system.idea_queue import original


class Boundaries(unittest.TestCase):
    def setUp(self):
        self.x, self.s = fixture("linear", 1500, 360)

    def test_allocation_ignores_labels(self):
        first = Design(self.x, self.s)
        other = self.x.assign(y=-self.x.y)
        second = Design(other, self.s)
        self.assertTrue(np.array_equal(first.units, second.units))
        self.assertFalse(first.layout().token.equals(second.layout().token))
        self.assertTrue((first.layout().fit_check == first.layout().fit_audit).all())

    def test_audit_cannot_rewrite_decision(self):
        d = Design(self.x, self.s)
        before = analyze(self.x, self.s)
        self.x.loc[d.audit, "y"] += 500
        after = analyze(self.x, self.s)
        self.assertEqual(before["selection_sha256"], after["selection_sha256"])
        self.assertNotEqual(before["audit"], after["audit"])
        self.x.loc[d.check, "y"] += 100
        shifted = analyze(self.x, self.s)
        self.assertEqual(before["search_sha256"], shifted["search_sha256"])
        self.assertNotEqual(before["selection_sha256"], shifted["selection_sha256"])

    def test_iid_repeats_are_atomic(self):
        self.x["extra"] = 0.
        frame = pd.concat([self.x, self.x.assign(y=self.x.y+1, extra=-0.)], ignore_index=True)
        d = Design(frame, self.s)
        self.assertTrue(np.array_equal(*np.split(d.units, 2)))
        result = analyze(frame, self.s)
        self.assertIn("reason", result["family"])
        self.assertEqual(result["profile"]["duplicates"]["conflicting_inputs"], len(d.search)//2)

    def test_groups_are_atomic(self):
        data, spec = fixture("group_noise", 1503, 480)
        d = Design(data, spec)
        for fit, val in d.folds + [(d.search, d.check), (d.check, d.audit)]:
            self.assertFalse(set(data.entity.iloc[fit]) & set(data.entity.iloc[val]))
        r = analyze(data, spec)
        self.assertTrue(all(x["association"]["holm_p"] is None for x in r["terms"]))
        self.assertEqual(r["audit"]["attempt_difference_interval"]["units"], len(d.audit)//6)

    def test_temporal_purging_and_simultaneous_events(self):
        a = self.x.assign(t=np.arange(len(self.x)), key="a", v=1.)
        data = pd.concat([a, a.assign(v=3.), a.assign(key="b", v=7.)], ignore_index=True)
        spec = Contract("y", "regression", "time", time="t", series="key", gap=5)
        d = Design(data, spec)
        for fit, val in d.folds + [(d.search, d.check), (d.check, d.audit)]:
            self.assertGreater(d.units[val].min()-d.units[fit].max(), 5)
        past = EventClock(d).lag(data.v.to_numpy(), 1)
        self.assertTrue(np.all(np.isnan(past[data.t == 0])))
        self.assertTrue(np.all(past[(data.t > 0) & (data.key == "a")] == 2.))
        self.assertTrue(np.all(past[(data.t > 0) & (data.key == "b")] == 7.))
        self.assertEqual(d.roles["simultaneous"], len(a))
        self.assertEqual(d.roles["gap_rows"], 30)
        self.assertGreater(d.roles["warmup"], 0)
        self.assertFalse(set(d.held) & set(d.layout().index[d.layout().phase == "unused"]))
        with self.assertRaises(ValueError):
            EventClock(d).lag(data.v.to_numpy(), 0)

    def test_bad_contracts_fail_early(self):
        for spec in (replace(self.s, group="x"), replace(self.s, split="time"), replace(self.s, gap=1),
                     replace(self.s, permutations=0), replace(self.s, metric="accuracy"),
                     replace(self.s, categorical=("y",)), replace(self.s, drop=("z", "z"))):
            with self.assertRaises(ValueError):
                Design(self.x, spec)
        with self.assertRaises(ValueError):
            Design(self.x.assign(y=np.inf), replace(self.s, task="classification"))
        with self.assertRaises(ValueError):
            Design(self.x.assign(y=1.), self.s)
        with self.assertRaises(ValueError):
            analyze(self.x, self.s, policy="auto")

    def test_proxy_quarantine_and_constant_only(self):
        df = self.x.assign(copy_y=self.x.y, bad_id=np.arange(len(self.x)), absent=np.nan)
        d = Design(df, self.s)
        self.assertEqual(Encoding(d, d.search).quarantine,
                         dict(copy_y="target_proxy", bad_id="possible_identifier", absent="constant"))
        x = df[["bad_id", "absent", "y"]]
        result = analyze(x, self.s)
        self.assertIsNone(result["decision"]["index"])
        self.assertEqual(result["audit"]["relative_gain"], 0)
        self.assertIn("Deep EDA", render(result))

    def test_missing_classes(self):
        d = Design(self.x, self.s)
        y = (self.x.y > 0).astype(float)
        y.iloc[d.audit] = 2.
        with self.assertRaisesRegex(ValueError, "missing from search"):
            Design(self.x.assign(y=y), replace(self.s, task="classification"))


class Mechanisms(unittest.TestCase):
    def test_demo_requires_increment_over_additive(self):
        df, spec = demonstration()
        r, members = analyze(df, spec, include_members=True)
        pick = r["terms"][r["decision"]["index"]]
        self.assertTrue(r["decision"]["accept"])
        self.assertEqual(pick["fields"], ["discount", "traffic"])
        self.assertGreater(pick["gain_over_additive"], .25)
        self.assertEqual(len(r["component_checks"]), 2)
        self.assertGreater(r["audit"]["gain_over_additive"], .25)
        self.assertTrue(pick["association"]["passes"])
        self.assertEqual(len(list(original(r["proposals"], set()))), len(r["proposals"]))
        self.assertEqual(set(members.position), set(range(len(df))))
        self.assertNotIn("demand", members)
        self.assertEqual(r["selection_sha256"], analyze(df, spec)["selection_sha256"])

    def test_positive_controls(self):
        for name, kind in [("xor", "interaction"), ("curve", "curve"), ("delay", "lag")]:
            with self.subTest(case=name):
                r = analyze(*fixture(name, 1500))
                row = r["terms"][r["decision"]["index"]]
                self.assertEqual(row["kind"], kind)
                self.assertGreater(r["audit"]["relative_gain"], .2)
                if kind == "lag":
                    self.assertEqual(row["lag"], 4)
                    self.assertIsNone(row["association"]["holm_p"])
                    self.assertGreater(r["audit"]["attempt_difference_interval"]["block_size"], 1)
                    self.assertTrue(r["profile"]["time"]["haar"])
                if kind == "curve":
                    self.assertIn("nonlinear_lead", r["profile"]["columns"]["x"]["flags"])

    def test_missing_indicator_explains_curve(self):
        for seed in range(1500, 1520):
            r = analyze(*fixture("missing", seed))
            if r["component_checks"]:
                ablations = {x["component"]: x["gain_vs_reference"] for x in r["component_checks"]}
                self.assertGreater(ablations["missing indicator only"], .4)
                self.assertLess(ablations["quadratic only"], .15)
                return
        self.fail("No shared signal detected")

    def test_multiclass_scores_and_unknown_categories(self):
        x, s = fixture("linear", 1502, 450)
        x["y"] = np.argmax(x[["x", "z", "u"]].to_numpy(), axis=1)
        s = replace(s, task="classification")
        x["cat"] = np.where(x.w < 0, "red", "blue")
        x.loc[Design(x, s).audit, "cat"] = "previously-unseen"
        for metric in ("accuracy", "brier"):
            r = analyze(x, replace(s, metric=metric))
            self.assertEqual(len(r["errors"]["audit"]["errors_by_class"]), 3)
            self.assertEqual(next(z for z in r["audit_shift"] if z["field"] == "cat")["novel_rate"], 1.)
            self.assertNotIn("previously-unseen", render(r))
            self.assertTrue(0 <= r["audit"]["control"] <= 2)

    def test_modes_reproduce_frozen_rules(self):
        x, s = fixture("null", 1505)
        arms = decision(Design(x.copy(), s))["choices"]
        for policy, arm in (("guarded", "screened"), ("explore", "unchecked")):
            r = analyze(x, s, policy=policy)
            d = r["decision"]
            self.assertEqual(arms[arm], r["terms"][d["index"]]["title"] if d["accept"] else None)
            if not d["accept"]:
                self.assertEqual(r["audit"]["control"], r["audit"]["policy"])

    def test_holm_counts_unavailable_tests(self):
        self.assertEqual(holm([.03, .002, .02, None]), [.06, .008, .06, None])
        self.assertEqual(holm([]), [])
        self.assertEqual(holm([.9, .8]), [1., 1.])


class ExternalAndEvidence(unittest.TestCase):
    def test_recover_planted_high_loss_region(self):
        x, s = fixture("linear", 1503, 900)
        x["bucket"] = np.where(x.w > .6, "rare", "usual")
        d = Design(x, s)
        layout = d.layout().iloc[d.held]
        # Synthetic failure injection for the diagnostic, never a quality estimate.
        pred = pd.DataFrame(dict(token=layout.token, prediction=(x.y+10*(x.w > .6)).iloc[d.held]))
        r = analyze(x, s, pred.iloc[::-1])
        self.assertEqual(r["decision"]["action"], "diagnose")
        self.assertNotIn("attempt", r["audit"])
        self.assertTrue(any("bucket" in row["fields"] and row["repeated_on_audit"] and row["test"]["passes"]
                            for row in r["errors"]["slices"]))
        for bad in (pred.iloc[1:], pred.assign(token="bad"), pred.assign(prediction=np.inf)):
            with self.assertRaises(ValueError):
                d.align(bad)
        with self.assertRaises(ValueError):
            Design(x.iloc[::-1], s).align(pred)

    def test_probability_contract(self):
        x, s = fixture("xor", 1502, 300)
        d = Design(x, s)
        p = pd.DataFrame(dict(token=d.layout().iloc[d.held].token, p0=.4, p1=.6))
        self.assertEqual(analyze(x, s, p)["reference"], "external")
        for bad in (p.assign(p1=.5), p.assign(p0=-.01, p1=1.01), p.rename(columns={"p1":"positive"})):
            with self.assertRaises(ValueError):
                d.align(bad)

    def test_portable_report_and_integrity(self):
        x, s = fixture("linear", 1504, 240)
        payload = "</script><script>alert(1)</script>"
        r, rows = analyze(x.rename(columns={"z": payload}), s, include_members=True)
        self.assertNotIn(payload, render(r))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"report"
            receipt = publish(root, r, rows)
            self.assertEqual(verify(root, receipt)[1]["decision"], r["decision"])
            with self.assertRaises(ValueError):
                publish(root, r)
            with self.assertRaises(ValueError):
                verify(root, "bad digest")
            (root/"report.html").write_text("changed")
            with self.assertRaises(ValueError):
                verify(root)
            f = Path(tmp)/"malformed.csv"
            f.write_text("a,a,y\n1,2,3")
            with self.assertRaises(ValueError):
                load_csv(f)

    def test_verified_cold_download(self):
        df, _ = fixture("linear", 1500)
        buffer = BytesIO()
        df.rename(columns={"y": "target"}).to_csv(buffer, sep="\t", compression="gzip", index=False)
        data = buffer.getvalue()
        with tempfile.TemporaryDirectory() as tmp, patch(
            "benchmarks.system.deep15_run.registry", return_value={"sample": ("regression", sha256(data).hexdigest())}
        ), patch("benchmarks.system.deep15_run.urlopen", return_value=BytesIO(data)) as fetch:
            self.assertEqual(len(dataset("sample", 150, Path(tmp)).x), len(df))
            self.assertEqual(len(dataset("sample", 1150, Path(tmp)).x), len(df))
            fetch.assert_called_once()
            (Path(tmp)/"sample.tsv.gz").write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "archive changed"):
                dataset("sample", 150, Path(tmp))

    def test_positive_and_negative_evidence(self):
        rows = read("deep15/controls.json")
        self.assertEqual(len(rows), len(SEEDS)*len(CASES))
        self.assertEqual({(r["case"], r["seed"]) for r in rows}, {(c, s) for s in SEEDS for c in CASES})
        for row in rows:
            if row["case"] in {"xor", "curve", "missing", "delay"}:
                self.assertGreater(row["guarded"]["gain"], 0.)
            if row["case"] in {"group_noise", "delay"}:
                self.assertIsNone(row["adjusted_hit"])
        self.assertEqual(sum(r["guarded"]["gain"] < 0 for r in rows if r["case"] == "null"), 1)

    def test_evidence_from_paired_decisions(self):
        seal, grades = read("deep15/freeze.json"), read("deep15/grade.json")
        self.assertEqual(summary(seal, grades), read("deep15/summary.json"))
        grades[next(iter(grades))]["150"]["decision"] = "tamper"
        with self.assertRaises(ValueError):
            summary(seal, grades)
        json.dumps(seal, allow_nan=False)
