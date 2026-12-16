"""Numerical, isolation and measurement tests for the two archive studies."""

import unittest
from pathlib import Path
import tempfile
import json
import zipfile

import numpy as np
from sklearn.metrics import roc_auc_score

from ml_system.auto import ranking, seal
from benchmarks.system.auto.tabular_replay import run
from benchmarks.system.auto.amlb_local.extensions.RigorPanel import trial
from benchmarks.system.auto.paired_tasks import contrasts


class Ranking(unittest.TestCase):
    def setUp(self):
        self.y = np.arange(77) % 4 == 0
        self.x = np.random.default_rng(411).integers(0, 8, (12, 77)) / 7
        self.names = [f"m{i // 3}_{i}" for i in range(len(self.x))]
        self.families = [k.split("_")[0] for k in self.names]

    def test_exact_moments_and_rare_class(self):
        for y in [self.y, np.arange(77) == 0]:
            a, b, n = ranking.moments(y, self.x)
            pairs = (self.x[:, y, None] - self.x[:, None, ~y]).reshape(12, -1)
            np.testing.assert_allclose(a, pairs @ pairs.T / pairs.shape[1], atol=1e-14)
            np.testing.assert_allclose(b, pairs.mean(1), atol=1e-14)
            self.assertEqual(n, y.sum())
            w, gap = ranking.solve(y, self.x)
            self.assertLessEqual(gap, 1e-6)
            self.assertAlmostEqual(w.sum(), 1)
            self.assertGreaterEqual(w.min(), 0)

            def objective(z):
                return np.mean((1 - z @ pairs) ** 2) + z @ z / n

            self.assertLessEqual(objective(w), objective(np.full(12, 1 / 12)) + 1e-9)
            np.testing.assert_allclose(
                ranking.auc(y, self.x), [roc_auc_score(y, x) for x in self.x]
            )

    def test_clone_and_order_invariance(self):
        original = ranking.fit(self.y, self.x, self.names, self.families, per_family=2)
        bank = dict(zip(self.names, self.x))
        score = ranking.apply(original["weights"], bank)
        copy = ranking.fit(
            self.y,
            np.vstack([self.x[::-1], self.x[1]]),
            self.names[::-1] + ["new"],
            self.families[::-1] + [self.families[1]],
            per_family=2,
        )
        np.testing.assert_array_equal(score, ranking.apply(copy["weights"], bank))
        self.assertEqual(original, copy)

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            ranking.auc(np.zeros(len(self.y)), self.x)
        for bad in [self.x - 1, self.x + 1, self.x * np.nan, self.x.T, self.x[0]]:
            with self.assertRaises(ValueError):
                ranking.fit(self.y, bad, self.names, self.families)
        with self.assertRaises(ValueError):
            ranking.fit(self.y, self.x, self.names, [])
        for w in [{"a": 2}, {"a": 1, "b": -1}, {"x": 1}, {"a": 0.5, "b": 0.5}]:
            with self.assertRaises(ValueError):
                ranking.apply(w, {"a": [1], "b": [0, 1]})

    def test_controls(self):
        r = run.choose(self.y, self.x, self.names)
        self.assertEqual(set(r["weights"]), set(run.RULES))
        self.assertAlmostEqual(
            r["validation"]["single"], ranking.auc(self.y, self.x).max()
        )
        self.assertGreaterEqual(
            r["validation"]["greedy"] + 1e-12, r["validation"]["single"]
        )
        for w in r["weights"].values():
            self.assertAlmostEqual(sum(w.values()), 1)

    def test_seal_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs.parquet").touch()
            with self.assertRaises(ValueError):
                run.freeze(root)
            with self.assertRaises(ValueError):
                run.verify(dict(source={}, folds={}))
            folder = root / "123" / "0"
            folder.mkdir(parents=True)
            meta = folder / "metadata.json"
            meta.write_text(
                json.dumps(
                    dict(
                        dataset="a",
                        fold=0,
                        dtype="float32",
                        models=["a"],
                        pred_val_shape=[1, 2],
                    )
                )
            )
            case = dict(name="a", task=123, metadata=[seal.sha(meta)])
            with zipfile.ZipFile(folder / "label-val.csv.zip", "w") as z:
                z.writestr("a", ",class\n0,1\n2,0\n")
            np.array([0, 1], dtype="<f4").tofile(folder / "pred-val.dat")
            run.read_fold(root, case, 0, "val", {"TRAIN": [0, 2]})
            with self.assertRaises(ValueError):
                run.read_fold(root, case, 0, "val", {"TRAIN": [2, 0]})
            meta.write_text("{}")
            with self.assertRaises(ValueError):
                run.read_fold(root, case, 0, "val", {"TRAIN": [0, 2]})

    def test_pairing(self):
        rows = {str(i): dict(a=0, b=1, c=0) for i in range(10)}
        c = contrasts(rows, "a", maximize=False)
        self.assertEqual(c["b"]["wins"], 10)
        self.assertEqual(c["b"]["holm"], 4 / 1024)
        self.assertEqual(c["c"]["ties"], 10)
        self.assertEqual(c["c"]["p"], 1)
        self.assertEqual(contrasts(rows, "a", maximize=True)["b"]["losses"], 10)
        with self.assertRaises(ValueError):
            contrasts(dict(rows, extra={"a": 1}), "a", maximize=True)

    def test_multiclass_decision_excludes_future(self):
        x = self.x.T.copy()
        x[0, 2] = np.nan
        y = np.arange(len(x)) % 3
        a = trial(x, y, x[:5], 79)
        b = trial(x, y, x[-5:] * 100, 79)
        for k in ["loss", "weights", "gap"]:
            np.testing.assert_array_equal(a[k], b[k])
        self.assertFalse(np.array_equal(a["models"], b["models"]))
        np.testing.assert_allclose((a["models"] @ a["weights"]).sum(1), 1)


class Audit(unittest.TestCase):
    def test_stack_contribution(self):
        import pandas as pd
        from ml_system.auto import contribution, mix, open_search

        card = dict(
            goal="Predict class",
            domain="table",
            family="mixed",
            unit="one row",
            data_origin="fixture",
            known_at="before decision",
            failure_cost="log loss",
            seconds=30,
            trials=3,
            contract=dict(
                task="classification", target="target", metric="log_loss", split="iid"
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data.csv"
            pd.DataFrame(dict(x=np.arange(360), target=np.tile([0, 1], 180))).to_csv(
                data, index=False
            )
            d = open_search.design(data, card)
            tokens = open_search.tokens(d)
            entries = []
            for name, p in (("x", 0.8), ("y", 0.2), ("copy", 0.8)):
                path = Path(tmp) / (name + ".csv")
                pd.DataFrame(dict(token=tokens, p0=p, p1=1 - p)).to_csv(
                    path, index=False
                )
                entries.append((name, Path(__file__), path))
            for rule in ("stack", "reserved-stack", "vote"):
                root = Path(tmp) / rule
                ticket = open_search.freeze(
                    root, data, card, entries, control="x", builtin=False
                )
                token = mix.freeze(root, data, ticket, rule=rule)
                if rule == "vote":
                    with self.assertRaises(ValueError):
                        contribution.freeze(root, data, token)
                    continue
                receipt = contribution.freeze(root, data, token)
                self.assertFalse((root / "audit.json").exists())
                path = root / "contribution.json"
                before = path.read_bytes()
                plan = seal.load(path, receipt)
                self.assertEqual(len(plan["cases"]), 2)
                self.assertEqual(plan["cases"][0]["removed"], ["copy", "x"])
                self.assertEqual(plan["cases"][0]["weights"], {"y": 1.0})
                plan["cases"].reverse()
                path.write_bytes(seal.encode(plan))
                with self.assertRaises(ValueError):
                    contribution.audit(root, data, seal.sha(path), entries)
                self.assertFalse((root / "audit.json").exists())
                path.write_bytes(before)
                report = contribution.audit(root, data, receipt, entries)
                self.assertEqual(
                    report, contribution.audit(root, data, receipt, entries)
                )
                self.assertEqual(report["cases"][1]["without"], report["control"])
                for case in report["cases"]:
                    self.assertAlmostEqual(
                        case["loss_increase"], case["without"] - report["full"]
                    )
                with self.assertRaises(ValueError):
                    contribution.freeze(root, data, token)
                (root / "contribution-audit.json").write_text("{}")
                with self.assertRaises(ValueError):
                    contribution.audit(root, data, receipt, entries)
