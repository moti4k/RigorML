from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from ml_system.auto import market, project, seal
from benchmarks.system.auto.move_gate import review
from benchmarks.system.tests.test_auto import fixture, CARD, C, ROOT


class MoveGate(unittest.TestCase):
    def test_scope_and_names(self):
        for names in (["flat"], [], ["queue", "queue"], ["f.py"], ["unknown"], [None]):
            with self.assertRaises(ValueError):
                market.menu(names)
        for k in ("magnitude", "queue", "probability", "frequency", "__dict__"):
            with self.assertRaises(ValueError):
                market.menu(custom={k: lambda: None})
        with self.assertRaises(ValueError):
            project.plan(dict(CARD, market_methods=["tree"]))
        self.assertEqual(
            list(
                project.plan(dict(CARD, market_methods=["queue"], trials=1))[
                    "hypotheses"
                ]
            ),
            ["flat", "queue"],
        )

    def test_no_events_excluded_from_conditional_regression(self):
        x = market.Clock(fixture().iloc[:6001], C).features
        import pandas as pd

        x = pd.concat([x, x, x], ignore_index=True)
        methods = market.menu(["constant_gate", "hurdle", "split_sign"])
        with threadpool_limits(limits=1):
            y = np.arange(len(x), dtype=float) % 2 + 1
            models = market.fit(x, y, 1, methods=methods)
            self.assertNotIn("probability", models)
            np.testing.assert_array_equal(
                market.predict(models, "hurdle", x),
                market.predict(models, "constant_gate", x),
            )
            y[::2] = 0
            models = market.fit(x, y, 1, methods=methods)
            np.testing.assert_allclose(
                market.predict(models, "constant_gate", x), y.mean()
            )
            self.assertTrue(np.all(market.predict(models, "hurdle", x) >= 0))
            np.testing.assert_allclose(
                market.predict(models, "split_sign", x), models[1].predict(x)
            )

    def test_custom_forecast_sees_a_single_clock_and_fit_only(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            p = root / "stream.parquet"
            fixture().to_parquet(p)
            calls = []

            def fit(x, y, seed):
                calls.append(len(x))

                def predict(row):
                    self.assertIsInstance(row, dict)
                    self.assertEqual(set(row), set(x.columns))
                    return row["queue"] * 20

                return predict

            def run(**kw):
                return market.freeze(
                    root,
                    p,
                    C,
                    lambda *_: None,
                    monotonic() + 15,
                    names=["outside", "queue"],
                    custom={"outside": fit},
                    **kw,
                )

            d = run()
            self.assertEqual(calls, [d["fit_rows"]])
            self.assertEqual(run(replay=True), d)
            self.assertEqual(
                list(market.grade(root, p, C, d)["scores"]),
                ["flat", "outside", "queue"],
            )
            bad = deepcopy(d)
            bad["method_order"] = ["flat", "queue", "outside"]
            with self.assertRaisesRegex(ValueError, "order"):
                market.grade(root, p, C, bad)
            with self.assertRaisesRegex(ValueError, "finite"):
                market.freeze(
                    root,
                    p,
                    C,
                    lambda *_: None,
                    monotonic() + 15,
                    names=["bad"],
                    custom={"bad": lambda *_: lambda row: np.nan},
                    replay=True,
                )

    def test_expanded_project_replays(self):
        with TemporaryDirectory() as t:
            p = Path(t) / "stream.parquet"
            fixture().to_parquet(p)
            card = json.loads((ROOT / "examples/auto/market-moves.json").read_bytes())
            run = Path(t) / "run"
            ticket = project.freeze(run, p, card, review=False, effort="quality")
            self.assertFalse((run / "summary.json").exists())
            result = project.verify(run, p, card, ticket)
            self.assertEqual(
                set(result["audit"]["scores"]), {"flat", *card["market_methods"]}
            )
            self.assertEqual(len(result["audit"]["sessions"]), 1)

    def test_published_outcome(self):
        report = json.loads((review.HERE / "results.json").read_bytes())
        self.assertEqual(report["plan"], seal.sha(review.HERE / "PLAN.md"))
        self.assertEqual(report["card"], seal.sha(review.CARD))
        cfg = json.loads(review.CARD.read_bytes())["contract"]
        detail = report["detail"]
        audit = report["audit"]
        self.assertEqual(review.evaluate(detail, audit, cfg), report["test"])
        self.assertFalse(report["test"]["passed"])
        self.assertEqual(detail["selected"], report["selected"])
        self.assertEqual(report["selected"], "flat")
        self.assertEqual(audit["matched"], sum(r["matched"] for r in audit["sessions"]))
        self.assertTrue(
            all(v["net_bps"] < 0 for k, v in audit["scores"].items() if k != "flat")
        )
        audit["sessions"][0]["history"] += 1
        with self.assertRaisesRegex(ValueError, "Unaccounted"):
            review.evaluate(detail, audit, cfg)

    def test_reflection_and_lock(self):
        from benchmarks.system.auto.move_gate import mirror, reflection

        d = json.loads((review.HERE / "mirror.json").read_bytes())
        lock = seal.load(review.HERE / "mirror-lock.json", d["ticket"])
        self.assertEqual(lock["inputs"]["code"], seal.sha(mirror.__file__))
        self.assertEqual(lock["inputs"]["plan"], seal.sha(review.HERE / "MIRROR.md"))
        self.assertEqual(d["changes"], [0] * 4)
        self.assertFalse(d["passes"])
        self.assertEqual(d["audit"]["scores"]["raw"], d["audit"]["scores"]["odd"])
        x = market.Clock(fixture().iloc[:6001], C).features
        y = np.arange(len(x), dtype=float)
        row = x.iloc[-1].to_dict()
        a, b, z = [mirror.factory(k)(x, y, 1) for k in ("raw", "odd", "even")]
        self.assertAlmostEqual(a(row), b(row) + z(row))
        self.assertAlmostEqual(b(row), -b(reflection.flip(row)))
        self.assertAlmostEqual(z(row), z(reflection.flip(row)))
