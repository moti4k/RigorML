"""Promotion and leakage checks for curve-based advice."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from benchmarks.system.auto.horizon import policy, example, report
from ml_system.auto import horizon, horizon_review, seal


def race(n=10):
    scope = dict(
        domain="x",
        metric="loss",
        baseline="base",
        direction="min",
        design="recipe-v1",
        stages=[1, 4, 8],
        margin=0.01,
    )

    def row(i):
        return dict(
            panel="development",
            family=f"group-{i}",
            split_sha256=sha256(str(i).encode()).hexdigest(),
            seed=10,
            unit=1,
            scores={"slow": [2.0, 1.5, 0.4 if i < 5 else 1.0], "fast": [1.2, 1.0, 1.0]},
        )

    old = dict(scope=scope, races=[row(i) for i in range(n)])
    current = row(100)
    pilot = dict(
        current,
        scope=scope,
        exclude=[],
        seconds={"slow": 2, "fast": 1},
        scores={k: v[:2] for k, v in current["scores"].items()},
    )
    return pilot, old, dict(scope=scope, race=current)


class TestForecast(unittest.TestCase):
    def test_slow_starter_and_cost(self):
        p, a, _ = race()
        s = horizon.estimate(p, a)
        self.assertEqual(s["order"], ["slow", "fast"])
        self.assertEqual(s["forecasts"]["slow"]["estimated_rate"], 0.75)
        self.assertAlmostEqual(s["forecasts"]["slow"]["expected_gain"], 0.45)
        for t in a["races"]:
            t["scores"]["fast"][2] = 0.9
        self.assertEqual(
            horizon.estimate(dict(p, seconds=dict(slow=100, fast=1)), a)["order"][0],
            "fast",
        )

    def test_only_complete_development(self):
        for error in (
            "duplicate",
            "extra",
            "missing",
            "alias",
            "nan",
            "design",
            "panel",
            "cost",
        ):
            p, a, _ = race()
            if error == "duplicate":
                a["races"].append(a["races"][0])
            if error == "extra":
                p["scores"]["slow"].append(0.1)
            if error == "missing":
                del a["races"][1]["scores"]["slow"]
            if error == "alias":
                a["races"][1]["family"] = "kaggle:group-0"
            if error == "nan":
                p["scores"]["slow"][0] = float("nan")
            if error == "design":
                a["scope"] = dict(a["scope"], stages=[1, 4, 18])
            if error == "panel":
                a["races"][0]["panel"] = "test"
            if error == "cost":
                p["seconds"]["slow"] = 0
            with self.subTest(error=error), self.assertRaises(ValueError):
                horizon.estimate(p, a)

    def test_families_and_maximize(self):
        p, a, _ = race(7)
        a["races"][0]["family"] = "kaggle:group-100"
        a["races"][1]["split_sha256"] = p["split_sha256"]
        a["races"].append(dict(a["races"][2], seed=999))
        self.assertEqual(horizon.estimate(p, a)["families"], 5)
        self.assertEqual(horizon.estimate(dict(p, exclude=["group-3"]), a)["order"], [])
        s = horizon.estimate(p, a)
        p["scope"]["direction"] = "max"
        for row in [p, *a["races"]]:
            row["scores"] = {k: [-x for x in v] for k, v in row["scores"].items()}
        self.assertEqual(horizon.estimate(p, a)["forecasts"], s["forecasts"])

    def test_closed_loop_preserves_prior(self):
        for size in (0, 10):
            p, a, r = race(size)
            before = deepcopy(a)
            decision = horizon.estimate(p, a)
            out, new = horizon_review.review(p, a, decision, r)
            self.assertEqual(a, before)
            self.assertEqual(out["rows"], size + 1)
            self.assertEqual(out["brier"] is None, not size)
            self.assertEqual(horizon.estimate(p, new)["families"], size)
            with self.assertRaises(ValueError):
                horizon_review.review(p, new, horizon.estimate(p, new), r)
            for bad in (
                dict(seed=0),
                dict(panel="test"),
                dict(unit=2),
                dict(scores={"slow": [1.0, 1.5, 0.4], "fast": [1.2, 1.0, 0.3]}),
            ):
                with self.assertRaises(ValueError):
                    horizon_review.review(
                        p, a, decision, dict(r, race=dict(r["race"], **bad))
                    )
            with self.assertRaises(ValueError):
                horizon_review.review(p, a, dict(decision, target=9000), r)

    def test_cli_and_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            p, a, r = example.inputs()
            token = seal.save(d / "archive", a)
            seal.save(d / "pilot", p)
            seal.save(d / "observed", r)
            cmd = [sys.executable, "-m", "rigorml", "auto"]
            inputs = [d / "pilot", "--history", d / "archive", "--expect", token]
            subprocess.check_output(
                [*cmd, "horizon", *inputs, "--save", d / "decision"]
            )
            check = [
                *cmd,
                "horizon-review",
                *inputs,
                "--decision",
                d / "decision",
                "--decision-sha",
                seal.sha(d / "decision"),
                "--observed",
                d / "observed",
                "--save",
                d / "new",
            ]
            out = json.loads(subprocess.check_output(check))
            self.assertEqual(out["next_receipt"], seal.sha(d / "new"))
            self.assertEqual(out["rows"], 39)
            self.assertNotEqual(
                subprocess.run(check, capture_output=True).returncode, 0
            )
            (d / "decision").write_bytes(b"{}")
            self.assertNotEqual(
                subprocess.run(check[:-2], capture_output=True).returncode, 0
            )

    def test_replay_does_not_skip_an_expensive_unseen_block(self):
        c = dict(
            name="control",
            seed=1,
            classes=2,
            split="d" * 64,
            setup=0.1,
            curves={
                k: {str(n): dict(loss=1.0, seconds=0.1) for n in policy.STEPS}
                for k in ("a", "b")
            },
        )
        order = policy.trial_order(c, c["curves"])
        c["curves"][order[0]]["256"].update(seconds=2, loss=0.001)
        out, _ = policy.replay(c, "breadth", 1)
        self.assertEqual(out["timeout"], [order[0], 256])
        self.assertEqual(out["used"], 1)
        self.assertEqual(out["loss"], 1)
        self.assertEqual(len(out["visited"]), 4)
        c["curves"][order[0]]["256"]["loss"] = 15.0
        self.assertEqual(policy.replay(c, "breadth", 1)[0], out)

    def test_pinned_study(self):
        results = report.evaluate(*report.archives())
        self.assertFalse(results["eligible_for_replication"])
        self.assertLess(
            results["brier"]["estimated_rate"], results["brier"]["historical_rate"]
        )
        self.assertEqual(results["overlaps"]["InlineSkate"], 6)
        main = results["budgets"]["8"]["vs"]["rank"]
        self.assertEqual((main["wins"], main["ties"], main["losses"]), (3, 10, 3))
        self.assertAlmostEqual(main["mean"], -0.02738841997)
        self.assertGreater(main["ci95"][1], 0)
