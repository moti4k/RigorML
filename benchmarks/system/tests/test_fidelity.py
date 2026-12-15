"""A pilot should have to earn the right to eliminate a candidate."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scipy.stats import beta

from benchmarks.system.auto.fidelity import example, report, sensitivity
from benchmarks.system.tests.test_allocation import CTX, job, plan, result, trial
from ml_system.auto import allocate, fidelity, seal


def race(n=90):
    scope = dict(
        {k: v for k, v in CTX.items() if k != "family"},
        design="test-policy-v1",
        pilot_units=1,
        target_units=8,
        data_fraction=1,
    )
    scores = dict(a=1, b=2, c=3, d=4)
    item = dict(scope=scope, panel="development", pilot=scores)
    history = [
        dict(
            item,
            family=f"hist{i}",
            split_sha256=sha256(str(i).encode()).hexdigest(),
            final=scores.copy(),
        )
        for i in range(n)
    ]
    return dict(
        item,
        context=CTX,
        history=history,
        margin=0.01,
        max_miss=0.1,
        looks=2,
        split_sha256="b" * 64,
    )


class FidelityTest(unittest.TestCase):
    def test_bounds(self):
        for m, n in ((0, 6), (1, 8), (2, 99), (9, 10), (324, 900)):
            self.assertAlmostEqual(
                fidelity.upper(m, n, 0.003), beta.ppf(0.997, m + 1, n - m), places=11
            )
        self.assertEqual(fidelity.upper(4, 4, 0.03), 1)
        self.assertEqual(fidelity.upper(0, 0, 0.03), 1)

    def test_cold_start_and_multiple_looks(self):
        self.assertEqual(fidelity.assess(race(0))["reason"], "no-history")
        short = race(9)
        self.assertEqual(fidelity.assess(short)["pause"], [])
        s = race(45)
        self.assertEqual(fidelity.assess(dict(s, looks=1))["keep_at_least"], 1)
        self.assertEqual(fidelity.assess(s)["reason"], "risk-unresolved")
        self.assertEqual(fidelity.assess(race())["pause"], ["b", "c", "d"])

    def test_rare_regime_ties_and_exceptions(self):
        s = race()
        self.assertEqual(
            fidelity.assess(dict(s, blockers=["No post-warmup validation"]))["pause"],
            [],
        )
        t = fidelity.assess(
            dict(s, pilot=dict(a=1, b=1, c=3, d=4), protect={"d": "Full window needed"})
        )
        self.assertEqual(t["pause"], ["c"])
        self.assertEqual(
            fidelity.assess(dict(s, minimum_keep=2))["advance"], ["a", "b"]
        )
        s["scope"]["direction"] = "max"
        self.assertEqual(
            fidelity.assess(dict(s, context=dict(CTX, direction="max")))["advance"],
            ["d"],
        )

    def test_delayed_winner_and_practical_tie(self):
        s = race()
        for row in s["history"]:
            row["final"]["d"] = 0.99
        self.assertEqual(fidelity.assess(s)["keep_at_least"], 1)
        for row in s["history"]:
            row["final"]["d"] = 0.98
        self.assertEqual(fidelity.assess(s)["pause"], [])
        self.assertEqual(fidelity.assess(s)["cutoffs"][0]["misses"], 90)

    def test_exclude_alias_out_of_scope_and_same_split(self):
        s = race(6)
        a, b, c, d, e, f = s["history"]
        a.update(family="kaggle:new-table")
        b.update(split_sha256=s["split_sha256"])
        c.update(scope=dict(c["scope"], pilot_units=3))
        d.update(family="known")
        e.update(family="kaggle:abc")
        f.update(family="abc")
        f["final"]["d"] = 0
        out = fidelity.assess(dict(s, exclude=["known"]))
        self.assertEqual((out["families"], out["excluded"]), (1, 4))
        self.assertEqual(out["cutoffs"][0]["misses"], 1)

    def test_malformed_and_leaked(self):
        s = race(2)
        for bad in (
            dict(final={}),
            dict(panel="test"),
            dict(history=s["history"] * 2),
            dict(pilot={"a": float("nan"), "b": 1}),
            dict(margin=-1),
            dict(looks=0),
            dict(scope=dict(s["scope"], pilot_units=8)),
            dict(protect={"d": ""}),
        ):
            with self.assertRaises(ValueError):
                fidelity.assess(dict(s, **bad))
        for bad in (
            dict(panel="test"),
            dict(final={"a": 0.1}),
            dict(final=None),
            dict(endpoint=3),
        ):
            with self.assertRaises(ValueError):
                fidelity.assess(dict(s, history=[dict(s["history"][0], **bad)]))

    def test_dependencies_can_require_completion_without_a_win(self):
        spec = plan(
            job("pilot"),
            job("scale", after_pilot="pilot"),
            job("win", after_win="pilot"),
        )
        first = allocate.allocate(spec, [])
        self.assertEqual(first["skipped"]["scale"], "awaiting-pilot")
        for status in ("failed", "stopped", "completed", "measured"):
            for value in (0.5, 0.8):
                r = result(first, seconds=75, status=status)
                if status == "measured":
                    r["comparison"] = trial(CTX["family"], candidate=value)
                wave = allocate.allocate(spec, [], previous=first, result=r)
                self.assertEqual(
                    [x["id"] for x in wave["queue"]],
                    ["scale"] if status in ("measured", "completed") else [],
                )
                self.assertEqual(wave["spent_seconds"], 75)
        for candidates in [
            (job("a", after_pilot="b"), job("b", after_win="a")),
            (job("a", after_pilot="b", after_win="b"), job("b")),
            (job("a", after_pilot="missing"),),
        ]:
            with self.assertRaises(ValueError):
                allocate.allocate(plan(*candidates), [])

    def test_screen_protects_pins_and_parents_and_cannot_change(self):
        s = race()
        p = plan(
            job("aa", 50, method="a"),
            job("bb", 50, method="b", required=True),
            job("cc", 50, method="c"),
            job("dd", 50, method="d"),
            job("next", 50, after_pilot="cc"),
        )
        w = allocate.allocate(p, [], screen=s)
        self.assertEqual(w["skipped"]["dd"], "paused-by-screen")
        self.assertEqual(w["screen"]["pinned_by_plan"], ["b", "c"])
        self.assertEqual(w["queue"][0]["id"], "bb")
        allocate.allocate(p, [], screen=deepcopy(s), previous=w)
        for v in (None, dict(s, margin=0.5)):
            with self.assertRaises(ValueError):
                allocate.allocate(p, [], previous=w, screen=v)
        for bad in (
            dict(mode="manual"),
            dict(history="blind"),
            dict(exclude=["other"]),
            dict(candidates=p["candidates"][:3]),
        ):
            with self.assertRaises(ValueError):
                allocate.allocate(dict(p, **bad), [], screen=s)

    def test_cli_receipt_and_offline_example(self):
        spec, p = example.example()
        self.assertNotIn("final", spec)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "input.json"
            campaign = Path(d) / "campaign.json"
            seal.save(campaign, p)
            token = seal.save(file, spec)
            cmd = [sys.executable, "-m", "rigorml", "auto"]
            report = json.loads(subprocess.check_output([*cmd, "fidelity", file]))
            self.assertEqual(report["receipt"], token)
            self.assertEqual(report["families"], 9)
            self.assertEqual(report["reason"], "risk-unresolved")
            args = [*cmd, "allocate", campaign, "--screen", file, "--screen-sha", token]
            wave = json.loads(subprocess.check_output(args))
            self.assertEqual(len(wave["queue"]), 8)
            file.write_bytes(file.read_bytes() + b"\n")
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)

    def test_linear_and_cpu_sensitivity(self):
        lin = sensitivity.linear()
        self.assertEqual(lin["results"]["quarter"]["misses"], 7)
        self.assertEqual(lin["results"]["half"]["serious"], 2)
        self.assertLess(lin["max_residual"], 1e-8)
        trial = sensitivity.replay()
        self.assertEqual(len(trial), 24)
        for group in trial:
            for c in group["cases"]:
                self.assertLessEqual(c["seconds"], group["cap"])
                self.assertGreaterEqual(c["gap"], 0)
        hits = {
            r["policy"]: r["hits"]
            for r in trial
            if r["side"] == "replication" and r["cap"] == 1
        }
        self.assertEqual(hits, dict(deep=12, late=0, successive=6, diverse=2))

    def test_benchmark(self):
        r = report.report()
        self.assertEqual(r["screen_at_256"]["full_16"]["misses"], 13)
        self.assertEqual(r["screen_at_256"]["quarter_256"]["misses"], 17)
        self.assertEqual(r["extension"]["top_two_at_256"]["misses"], 12)
        self.assertEqual(r["extension"]["max_prefix_error"], 0)
        self.assertEqual(
            r["extension"]["by_architecture"]["lstm"]["end_1024_minus_256"]["wins"], 32
        )
        sample = r["test"]["panels"]["replication"]
        self.assertEqual(sample["tasks"], 10)
        self.assertAlmostEqual(
            sample["diverse_minus_successive"]["mean"], 0.09039567738
        )
        self.assertGreater(sample["diverse_minus_successive"]["ci95"][1], 0)
