import gzip
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.dummy import DummyClassifier

from benchmarks.system import planning_c86 as trial
from benchmarks.system.planning_race import comparisons
from ml_system import exploration, investigate, race
from ml_system.campaign.measured import measured


class InvestigationTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(dict(row=range(16), unit=np.repeat(range(4), 4), t=np.tile(range(4), 4),
            x=[0, 9, 0, 3, 10, 4, 8, 3] * 2, z=list(range(16)), y=[0, 0, 1, 1] * 4))

    def test_capabilities_before_lexical_similarity(self):
        def read(text, **kw):
            return investigate.research(text, "classification", "accuracy", **kw)
        balance = read("Predict balance direction from paired loads and distances")
        ids = {x["id"] for x in balance["task_ideas"]}
        self.assertIn("boosted-tree-tuning-control", ids)
        self.assertTrue(ids.isdisjoint({"local-residual-denoising", "direct-horizon",
                                      "matched-game-resource-coverage-and-worker-assignment"}))
        self.assertEqual(balance["team_reports"], [])
        query = "text classification NB log ratios"
        allowed = read(query, available=["text-input"])
        blocked = read(query, unavailable=["text-input"])
        self.assertIn("nbsvm", [r["id"] for r in allowed["papers"]])
        self.assertNotIn("nbsvm", [r["id"] for r in blocked["papers"]])
        self.assertEqual(len(read("DART")["team_reports"]), 2)
        with self.assertRaises(ValueError):
            investigate.plan(query, self.frame, "y", prior=balance, task="classification", metric="accuracy")

    def test_incomplete_or_same_role(self):
        for kw in [{"time": "y"}, {"group": "unknown"}, {"reference": self.frame}]:
            with self.assertRaises(ValueError):
                exploration.describe(self.frame, "y", **kw)

    def test_copy_and_recode_quarantine(self):
        f = self.frame.assign(copied=self.frame.y, recoded=1-self.frame.y)
        out = investigate.plan("classifier", f, "y", task="classification", metric="accuracy",
                               group="unit", ids=["row"], use_notebooks=False)
        self.assertEqual(out["status"], "review_required")
        self.assertEqual(out["development"]["target_proxies"], ["copied", "recoded"])
        self.assertFalse(out["hypotheses"])
        self.assertTrue(out["audits"])

    def test_time_and_group_boundary(self):
        f = self.frame
        test = f.drop(columns="y")
        overlap = exploration.describe(f, "y", group="unit", reference=test)
        self.assertEqual(overlap["groups"]["overlap"], 4)
        self.assertTrue(overlap["blockers"])
        backward = exploration.describe(f, "y", group="unit", time="t", reference=test)
        self.assertTrue(backward["blockers"])
        future = exploration.describe(f, "y", group="unit", time="t", reference=test.assign(t=test.t+4))
        self.assertFalse(future["blockers"])
        self.assertEqual(future["contrast_rows"], [16, 16])

    def test_duplicate_and_contrast(self):
        f = self.frame[["x", "y"]]
        out = exploration.describe(f, "y", reference=pd.DataFrame({"x": [40, 42, 43]}))
        self.assertEqual(out["duplicate_inputs"]["excess_rows"], 10)
        self.assertEqual(out["duplicate_inputs"]["conflicting_signatures"], 1)
        self.assertEqual(out["drift_flags"], ["x"])
        self.assertEqual(out["predictors"]["x"]["drift"]["ks"], 1.)

    def test_escaped_report_and_stable_plan(self):
        f = self.frame.rename(columns={"x": "<script>alert(1)</script>"})
        def run(rows):
            return investigate.plan("tabular <script>", rows, "y", task="classification", metric="accuracy",
                                    group="unit", ids=["row"], k=3, use_notebooks=False)
        one, two = run(f), run(f.sample(frac=1, random_state=8))
        self.assertEqual(one, two)
        self.assertEqual(len(one["hypotheses"]), 3)
        self.assertEqual(one["audits"][0]["id"], "group-transfer")
        self.assertNotIn("<script>", investigate.html(one))
        json.dumps(one, allow_nan=False)

    def test_forecast(self):
        row = investigate.plan("forecast with lag features and target history", self.frame, "y",
                               task="regression", time="t", group="unit", ids=["row"],
                               metric="rmse", available=["target-history"], k=6)
        self.assertEqual(row["audits"][0]["id"], "availability")
        self.assertEqual(row["hypotheses"][0]["id"], "window-shape")
        self.assertTrue(any(r["code"] for r in row["hypotheses"]))
        self.assertNotIn("y", row["development"]["predictors"])
        self.assertNotIn("calibration", [r["id"] for r in row["hypotheses"]])

    def test_no_partial_recovery_of_excluded_study(self):
        self.assertIsNone(measured("interactions", ["openml-11"]))
        self.assertIsNone(measured("regularization", ["banknote authentication"]))
        self.assertEqual(measured("interactions")["scores"]["accuracy"]["wins"], 8)


class PlanningChecks(unittest.TestCase):
    def test_receipts_and_results(self):
        root = Path(trial.__file__).parent
        packet = json.loads(gzip.decompress((root/"planning-c86-prompts.json.gz").read_bytes()))
        votes = json.loads((root/"planning-c86-votes.json").read_bytes())
        trial.check(packet, votes)
        raw = json.loads((root/"planning-c86-results.json").read_bytes())
        self.assertEqual(raw["receipt"], trial.digest(votes))
        self.assertEqual(raw["splits"], packet["splits"])
        self.assertEqual(trial.report(raw["results"]), json.loads((root/"planning-c86-summary.json").read_bytes()))
        for row in raw["results"]:
            for name, pair in row["choices"].items():
                best = min("0"+pair, key=lambda a: (-row["oof"][a], a))
                self.assertEqual(row["winners"][name], best)
        jobs = json.loads((root/"planning-c87-results.json").read_bytes())
        self.assertTrue(all(r["trace"]["fits"] == 10 for r in jobs))
        self.assertEqual(comparisons(jobs), json.loads((root/"planning-c87-summary.json").read_bytes()))

    def test_pure_tie_and_bad_group(self):
        x = pd.DataFrame({"v": range(60)})
        y = np.arange(60) % 2
        g = np.repeat(np.arange(6), 10)
        folds = list(GroupKFold(n_splits=3).split(x, y, g))
        models = {k: DummyClassifier(strategy="prior") for k in "abcd"}
        result = race.screen(x, y, g, folds, models)
        self.assertEqual(result.trace["fits"], 10)
        self.assertEqual(result.winner, ("a",))
        self.assertEqual(result.trace["mean"], .5)
        self.assertTrue(np.all(result.predict_proba(x) == .5))
        with self.assertRaises(ValueError):
            race.screen(x, y, np.zeros(len(x)), folds, models)
        with self.assertRaises(ValueError):
            race.screen(x, y, g, [folds[0]]*3, models)
        with self.assertRaises(ValueError):
            race._valid(np.array([[.4, .4]]), 1, 2)
