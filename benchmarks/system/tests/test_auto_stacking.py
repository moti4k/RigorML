"""Gradients, repeated units, unseen labels, trace integrity and counterfactuals."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import check_grad

from ml_system.auto import mix, open_search, stacking
from ml_system.auto.seal import load, save
from ml_system.deep_eda.design import Design, Contract


class Stacking(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rng = np.random.default_rng(77)

    def test_gradients_and_certificate(self):
        for metric in stacking.METRICS:
            for n in (16, 83):
                with self.subTest(metric=metric, n=n):
                    w = np.array([0.3, 0.3, 0.4])
                    if metric == "rmse":
                        y = self.rng.normal(size=n)
                        bank = self.rng.normal(size=(n, 1, 3))
                    else:
                        y = self.rng.integers(0, 4, n)
                        bank = self.rng.dirichlet(np.ones(4), size=(n, 3)).transpose(
                            0, 2, 1
                        )
                    f = stacking.objective(bank, y, metric, n)
                    error = check_grad(lambda z: f(z)[0], lambda z: f(z)[1], w)
                    self.assertLess(error, 1e-5)
                    weights, gap = stacking.solve(bank, y, metric, n)
                    self.assertLessEqual(gap, 1e-6)
                    self.assertAlmostEqual(weights.sum(), 1)
                    self.assertGreaterEqual(weights.min(), 0)
                    self.assertLessEqual(
                        f(weights)[0], min(f(z)[0] for z in np.eye(3)) + 1e-6
                    )
                    if metric == "rmse":
                        scaled, _ = stacking.solve(
                            bank * 500 + 5, y * 500 + 5, metric, n
                        )
                        np.testing.assert_allclose(scaled, weights, atol=1e-6)

    def test_elapsed_time_and_disjoint_groups(self):
        for split in ("group", "time"):
            key = "group" if split == "group" else "time"
            frame = pd.DataFrame(
                dict(
                    x=self.rng.normal(size=510),
                    unit=np.repeat(np.arange(255), 2),
                    y=self.rng.integers(0, 2, 510),
                )
            )
            contract = Contract(
                target="y",
                task="classification",
                metric="log_loss",
                split=split,
                gap=3 if key == "time" else 0,
                **{key: "unit"},
            )
            card = dict(domain="table", contract=vars(contract))
            d = Design(frame, contract)
            a, b = stacking.partition(d)
            self.assertFalse(set(d.units[d.check[a]]) & set(d.units[d.check[b]]))
            if d.timed:
                self.assertGreater(
                    d.units[d.check[b]].min() - d.units[d.check[a]].max(), contract.gap
                )
            bank = {
                k: self.rng.dirichlet([1, 1], size=len(d.check))
                for k in ("slow", "fast")
            }
            original = stacking.allocate(d, card, bank, reserve=True)
            bank["copy"] = bank["slow"].copy()
            clone = stacking.allocate(d, card, bank, reserve=True)
            self.assertEqual(clone["distinct"], 2)
            self.assertAlmostEqual(
                original["weights"].get("slow", 0),
                2 * clone["weights"].get("copy", 0),
                places=6,
            )
            d.y[d.audit] = 1 - d.y[d.audit]
            d.y[d.check[a]] = 1 - d.y[d.check[a]]
            for p in bank.values():
                p[a] = 0.5
            self.assertEqual(stacking.allocate(d, card, bank, reserve=True), clone)

    def test_zero_probabilities_and_rejections(self):
        y = np.tile([0, 1], 32)
        preds = np.repeat(np.eye(2)[None, :, :], len(y), axis=0)
        weights, gap = stacking.solve(preds, y, "log_loss", len(y))
        np.testing.assert_allclose(weights, [0.5, 0.5], atol=1e-7)
        self.assertLessEqual(gap, 1e-6)
        d = Design(
            pd.DataFrame(dict(x=np.arange(len(y)), y=y)),
            Contract("y", "classification", "iid", "log_loss"),
        )
        with self.assertRaisesRegex(ValueError, "12 distinct"):
            stacking.partition(d)
        with self.assertRaisesRegex(ValueError, "supports"):
            stacking.allocate(
                d, dict(domain="table", contract=dict(metric="accuracy")), {"m": preds}
            )

    def test_freeze_and_replay(self):
        card = dict(
            goal="Predict class",
            domain="table",
            family="mixed",
            unit="one row",
            data_origin="fixture",
            known_at="before decision",
            failure_cost="log loss",
            seconds=30,
            trials=2,
            contract=dict(
                task="classification", target="target", metric="log_loss", split="iid"
            ),
        )
        data = self.root / "data.csv"
        pd.DataFrame(dict(x=np.arange(360), target=np.tile([0, 1], 180))).to_csv(
            data, index=False
        )
        d = open_search.design(data, card)
        entries = []
        tokens = open_search.tokens(d)
        for k, r in (("x", 0.8), ("y", 0.2)):
            f = self.root / (k + ".csv")
            pd.DataFrame(dict(token=tokens, p0=r, p1=1 - r)).to_csv(f, index=False)
            entries.append((k, Path(__file__), f))
        for rule in ("stack", "reserved-stack", "vote", "legacy"):
            root = self.root / rule
            ticket = open_search.freeze(
                root, data, card, entries, control="x", builtin=False
            )
            token = mix.freeze(
                root, data, ticket, rule="vote" if rule == "legacy" else rule
            )
            if rule == "legacy":
                saved = root / "allocation.json"
                recipe = load(saved, token)
                del recipe["rule"]
                recipe["mix"] = mix.LEGACY_VOTE
                saved.unlink()
                token = save(saved, recipe)
            r = mix.audit(root, data, token, entries)
            self.assertEqual(r.get("rule", "legacy"), rule)
            self.assertAlmostEqual(sum(r["weights"].values()), 1.0)
            self.assertEqual(mix.audit(root, data, token, entries), r)
            with self.assertRaisesRegex(ValueError, "Already scored"):
                mix.freeze(root, data, ticket, rule="stack")
            file = root / "allocation.json"
            recipe = json.loads(file.read_bytes())
            recipe["weights"] = {"x": 1.0}
            file.write_text(json.dumps(recipe))
            with self.assertRaises(ValueError):
                mix.audit(root, data, token, entries)
