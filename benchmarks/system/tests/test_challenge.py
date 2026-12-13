from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from ml_system import challenge as c
from ml_system import challenge_policy as p
from ml_system import structure

SIMPLE = """from sklearn.dummy import DummyRegressor
def fit(x,y,*,metric,seed):
    assert set(x.columns) == {"a", "season"}
    return DummyRegressor().fit(x,y)
"""

CHANGED = """from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
def fit(x,y,*,metric,seed):
    return make_pipeline(ColumnTransformer([("a", "passthrough", ["a"])]),LinearRegression()).fit(x,y)
"""


class ChallengeTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.d = Path(self.temp.name)
        self.x = pd.DataFrame(dict(a=np.arange(200) % 7, t=np.arange(200),
                                   season=["spring"] * 140 + ["fall"] * 60))
        self.x["y"] = 3. * self.x.a
        self.cfg = dict(task=dict(name="demand", target="y", metric="rmse", split="time", time="t", gap=2),
                        seed=11, time_block=2, guard=["season"])

    def test_splits(self):
        for kind in ("group", "time"):
            cfg = dict(task=dict(name="x", target="y", metric="rmse", split=kind, **{kind: "t"},
                                 gap=2 if kind == "time" else 0))
            data = pd.concat([self.x, self.x], ignore_index=True)
            parts, folds = p.partition(data, p.contract(cfg, data))
            keys = {k: data.iloc[v].t.to_numpy() for k, v in parts.items()}
            for a, b in [(keys["dev"], keys["confirm"]), (keys["confirm"], keys["audit"]),
                         *[(keys["dev"][a], keys["dev"][b]) for a, b in folds]]:
                self.assertFalse(set(a) & set(b))
                if kind == "time":
                    self.assertLess(max(a)+2, min(b))
        bad = dict(self.cfg, guard=["y"])
        with self.assertRaises(ValueError):
            p.contract(bad, self.x)

    def test_variable_label_delay(self):
        df = pd.concat([self.x, self.x], ignore_index=True)
        df["known"] = df.t - 1
        df["resolved"] = df.t + 4
        df.loc[60, "resolved"] = 145
        df.loc[130, "resolved"] = 150
        cfg = p.contract(dict(self.cfg, available_at="known", label_end="resolved"), df)
        self.assertEqual(cfg["task"]["features"], ["a", "season"])
        parts, folds = p.partition(df, cfg)
        dev, confirm, audit = (df.iloc[parts[k]] for k in ("dev", "confirm", "audit"))
        self.assertNotIn(60, dev.t.values)
        self.assertNotIn(130, confirm.t.values)
        for a, b in [(dev, confirm), (confirm, audit), *[(dev.iloc[a], dev.iloc[b]) for a, b in folds]]:
            self.assertLess(a.resolved.max(), b.t.min())
            self.assertTrue((a.t.value_counts() == 2).all())
        with self.assertRaisesRegex(ValueError, "released"):
            p.partition(df.assign(known=df.t + 1), cfg)
        with self.assertRaisesRegex(ValueError, "released"):
            p.clock_values(df.assign(known=df.t + 1), cfg, serving=True)
        dates = df.copy()
        for col in ("t", "resolved", "known"):
            dates[col] = pd.to_datetime(dates[col], unit="s", utc=True).astype(str)
        self.assertEqual(p.partition(dates, cfg)[1], folds)

    def test_latest_fold_and_evidence(self):
        cfg = p.contract(self.cfg, self.x)
        control = dict(pooled=1, folds=[1., 1., 1.])
        why = p.screen(cfg, control, {"mixed": dict(pooled=.8, folds=[.5, .5, 1.1])})
        self.assertIsNone(why["finalist"])
        y = self.x.y.to_numpy()
        decision = p.confirm(cfg, self.x.iloc[:8], None, y[:8]+1, y[:8])
        self.assertEqual(decision["reason"], "insufficient_support")
        self.assertEqual(p.confirm(cfg, self.x, None, y, y)["reason"], "margin_unconfirmed")
        with self.assertRaises(ValueError):
            p.check(np.ones((8, 2)), 8, [0, 1])

    def start(self):
        f = self.d / "train.csv"
        self.x.to_csv(f, index=False)
        self.root = self.d / "challenge"
        self.file = self.d / "plain.py"
        self.file.write_text(SIMPLE)
        c.start(self.root, f, self.cfg, self.file, "constant", mode="phases")
        self.file.write_text(CHANGED)
        return c.Run(self.root)

    def test_full_path(self):
        r = self.start()
        self.assertEqual((r.arms/"control/entry.py").read_text(), SIMPLE)
        r.research(brief="Forecast demand ahead")
        saved = c.read(self.root / "refined.json")
        self.assertEqual(saved["control"], r.result("control")["model"])
        self.assertIn("original_errors", saved["study"]["structure"])
        self.assertTrue((self.root / "refined.study.html").is_file())
        with self.assertRaises(ValueError):
            r.audit()
        with self.assertRaises(ValueError):
            r.fit("a", "paper", "uncited", script=self.file)
        r.fit("linear", "independent", "target is linear", script=self.file)
        with self.assertRaises(ValueError):
            r.fit("linear", "independent", "repeated", script=self.file)
        # Confirmation works while the audit data is physically absent.
        audit = self.root / "held/audit.parquet"
        audit.rename(self.d/"offline")
        selected = r.decide()
        self.assertEqual(selected["selected"], "linear")
        self.assertEqual(selected["fallback_rows"], 8)
        self.assertEqual(selected, r.decide())
        with self.assertRaises(ValueError):
            r.fit("peek", "independent", "too late", script=self.file)
        (self.d/"offline").rename(audit)
        report = r.audit()
        self.assertEqual(report["gain"], 0)
        self.assertEqual(report["fallback_rows"], 50)
        self.assertEqual(report, r.audit())
        self.x[["a", "season"]].to_csv(self.d/"input.csv", index=False)
        out = self.d/"out.csv"
        r.predict(self.d/"input.csv", out)
        pred = pd.read_csv(out)["y"]
        np.testing.assert_allclose(pred[:140], self.x.y[:140], atol=1e-8)
        self.assertEqual(pred[140:].nunique(), 1)
        (r.arms/"linear/model.joblib").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            r.choice()

    def test_failed_worker_preserves_original(self):
        self.cfg["max_fits"] = 8
        r = self.start()
        self.file.write_text("raise ValueError('bad fit')")
        with self.assertRaisesRegex(RuntimeError, "bad fit"):
            r.fit("bad", "data", "worker fails", script=self.file)
        with self.assertRaisesRegex(ValueError, "budget"):
            r.fit("another", "data", "retry", script=self.file)
        self.assertEqual(r.status()["fit_charge"], 8)
        self.assertEqual(r.decide()["selected"], "control")
        self.assertEqual(r.audit()["gain"], 0)

    def test_real_receipts(self):
        study = c.read(Path(__file__).parents[1] / "challenge/results.json")
        panels = study["panels"]
        self.assertEqual(len(panels), 16)
        self.assertEqual(sum(a["fit_charge"] for v in panels.values() for a in v["arms"].values()), 192)
        for v in panels.values():
            self.assertEqual(study["original"], v["arms"]["control"]["script"])
            if v["selected"] == "control":
                self.assertEqual(v["audit"]["gain"], 0)
            else:
                self.assertGreater(v["confirmation"]["comparisons"]["control"]["interval"][0], 0)
        self.assertLess(panels["seoul-1091"]["audit"]["gain"], 0)
        self.assertGreater(panels["ionosphere-1091"]["audit"]["gain"], 0)

    def test_geometry(self):
        a = np.linspace(-1, 1, 200)
        d = pd.DataFrame(dict(z=a, twice=2*a, proxy=a*a, target=a*a, t=np.arange(200), code=[0]*150+[1]*50))
        r = structure.analyze(d, "target", time="t")
        self.assertEqual(r["geometry"]["rank"], 3)
        self.assertEqual(r["state_shift"]["code"]["unseen_rows"], 50)
        self.assertIn("inspect_nonlinearity", r["associations"][0]["flags"])
        self.assertIn("inspect_target_proxy", r["associations"][2]["flags"])
