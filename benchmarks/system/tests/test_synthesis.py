"""Nonlinear discovery, degenerate signals, sealed evaluation and strict row identity."""

from argparse import Namespace
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from ml_system.auto import seal, synthesis as s
from benchmarks.system.auto.synthesis import study, grade


class Synthesis(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = pd.DataFrame(
            rng.normal(size=(500, 3)), columns=["leader", "distance", "noise"]
        )
        self.b = self.x.noise.to_numpy()
        self.y = self.b + (self.x.distance * self.x.leader).to_numpy()

    def test_interaction_improves_query_without_using_query_statistics(self):
        model = list(s.derive(self.x[:300], self.b[:300], self.y[:300]))
        a = s.predict(model[0], self.x[300:], self.b[300:])
        last = json.loads(json.dumps(model[-1]))
        b = s.predict(last, self.x[300:], self.b[300:])
        self.assertLess(study.rmse(b, self.y[300:]), 0.6 * study.rmse(a, self.y[300:]))
        self.assertGreater(last["distinct"], 0)
        self.assertLess(last["distinct"], last["evaluated"])
        self.assertEqual(
            list(s.derive(self.x[:300], self.b[:300], self.y[:300], rounds=1)),
            model[:2],
        )
        np.testing.assert_allclose(
            s.predict(last, self.x.iloc[300:309], self.b[300:309]), b[:9]
        )
        with self.assertRaises(ValueError):
            s.predict(last, self.x.iloc[:, ::-1], self.b)

    def test_affine_aliases_cannot_claim_a_new_direction(self):
        x = pd.DataFrame(dict(one=np.ones(500), bit=np.arange(500) % 2))
        m = list(s.derive(x, self.b, self.y))[-1]
        self.assertIsNone(m["term"])
        self.assertEqual(m["distinct"], 0)
        self.assertEqual(s.describe(m), "linear only")
        self.assertIsNone(list(s.derive(self.x, self.b, self.b))[-1]["term"])

    def test_reject_invalid_shapes_and_values(self):
        for x in (
            self.x[:3],
            self.x.assign(bad=np.inf),
            self.x.assign(bad=np.nan),
            self.x.iloc[:, [1, 1]],
        ):
            with self.assertRaises(ValueError):
                list(s.derive(x, self.b, self.y))
        for kw in [dict(rounds=0), dict(width=True), dict(rounds=6)]:
            with self.assertRaises(ValueError):
                list(s.derive(self.x, self.b, self.y, **kw))
        with self.assertRaises(ValueError):
            list(s.derive(self.x, self.b[:, None], self.y))
        with self.assertRaises(ValueError):
            s._tree(["eval", 0, 1], self.x.to_numpy())
        with self.assertRaises(ValueError):
            s._tree(-1, self.x.to_numpy())

    def test_cli_and_disjoint_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            a = Namespace(
                fit=d / "f.csv", query=d / "q.csv", output=d / "out", rounds=2, width=3
            )
            x = self.x.assign(token=[f"{n:05d}" for n in range(500)], base=self.b)
            x.iloc[:300].assign(target=self.y[:300]).to_csv(a.fit, index=False)
            x.iloc[299:].to_csv(a.query, index=False)
            with self.assertRaises(ValueError):
                s.main(a)
            x.iloc[300:].assign(target=0).to_csv(a.query, index=False)
            with self.assertRaises(ValueError):
                s.main(a)
            x.iloc[300:].to_csv(a.query, index=False)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                s.main(a)
            info = seal.load(
                a.output / "models.json", json.loads(buf.getvalue())["receipt"]
            )
            p = a.output / "predictions.csv"
            self.assertEqual(seal.sha(p), info["predictions"])
            output = pd.read_csv(p, dtype={"token": str})
            self.assertEqual(output.token[0], "00300")
            self.assertEqual(
                output.columns.tolist(),
                ["token", "base", "linear", "round_1", "round_2"],
            )
            with self.assertRaises(ValueError):
                s.main(a)

    def test_frozen_panel(self):
        folder = study.HERE
        receipt = (folder / "decisions.sha256").read_text().strip()
        decision = seal.load(folder / "decisions.json", receipt)
        score = json.loads((folder / "results.json").read_bytes())
        self.assertEqual(receipt, score["receipt"])
        self.assertEqual(seal.sha(study.INPUTS), decision["files"][0])
        self.assertEqual(len(decision["runs"]), len(score["runs"]))
        for x, y in zip(decision["runs"], score["runs"]):
            self.assertEqual((x["name"], x["fold"]), (y["name"], y["fold"]))
            expected = {k: min(v, key=x["check"].get) for k, v in study.MENUS.items()}
            self.assertEqual(x["selected"], expected)
            self.assertEqual(y["selected"], expected)
        summary = grade.summarize(score["runs"])
        for task, r in summary.items():
            for panel in ("full", "unique"):
                for k, v in r[panel].items():
                    self.assertAlmostEqual(v, score["summary"][task][panel][k])
        self.assertEqual(sum(m["excluded"] for m in summary.values()), 9534)
        self.assertAlmostEqual(
            np.mean([m["full"]["deep"] for m in summary.values()]), 0.9489, places=4
        )
        with self.assertRaises(ValueError):
            grade.summarize(score["runs"][:-1])
