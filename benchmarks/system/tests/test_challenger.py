"""Cross-family validation, admission limits and an isolated CLI dry run."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from benchmarks.system.auto.decisions import partners
from benchmarks.system.tests.test_horizon import race
from ml_system.auto import challenger, seal


class PartnerTests(unittest.TestCase):
    def setUp(self):
        self.p, self.a, _ = race()
        self.p["scores"]["decoy"] = [2, 1.1]
        self.p["seconds"]["decoy"] = 1
        for obs in self.a["races"]:
            obs["scores"]["decoy"] = [2, 1.1, 1.2]

    def test_complementarity_and_rank_ties(self):
        self.assertEqual(
            challenger.ranks(dict(a=2, b=2, c=3)), dict(a=0.25, b=0.25, c=1)
        )
        r = challenger.recommend(self.p, self.a)
        self.assertEqual(r["pair"], ["fast", "slow"])
        self.assertEqual(r["next_by_score"], "decoy")
        self.assertEqual(r["history_vs_runner_up"]["better"], 5)
        self.assertEqual(r["history_vs_runner_up"]["same"], 5)
        self.assertEqual(r["mode"], "shadow")

    def test_warning_when_one_task_drives_the_relative_gain(self):
        for i, row in enumerate(self.a["races"]):
            row["scores"]["fast"][-1] = 3
            row["scores"]["slow"][-1] = 0.001 if i == 0 else 2
            row["scores"]["decoy"][-1] = 1
        advice = challenger.recommend(self.p, self.a)
        self.assertEqual(advice["pair"], ["fast", "slow"])
        self.assertEqual(
            advice["cautions"], ["raw-loss-higher", "one-family-can-reverse"]
        )
        self.assertEqual(advice["history_vs_runner_up"]["worse"], 9)

    def test_cost_reserve_and_abstention(self):
        budget = dict(
            remaining_seconds=10,
            reserve_seconds=3,
            finish_seconds=dict(fast=3, decoy=4, slow=5),
        )
        r = challenger.recommend(self.p, self.a, budget)
        self.assertEqual(r["pair"], ["fast", "decoy"])
        self.assertEqual(r["candidates"]["decoy"]["pair_seconds"], 7)
        self.assertEqual(
            challenger.recommend(self.p, self.a, dict(budget, reserve_seconds=4))[
                "pair"
            ],
            [],
        )
        for bad in [
            dict(budget, reserve_seconds=0),
            dict(budget, finish_seconds={"slow": 1}),
        ]:
            with self.assertRaises(ValueError):
                challenger.recommend(self.p, self.a, bad)
        self.a["races"] = self.a["races"][:4]
        self.assertEqual(
            challenger.recommend(self.p, self.a)["reason"], "insufficient-history"
        )

    def test_hidden_families_have_no_effect(self):
        self.p["exclude"] = ["kaggle:group-1"]
        self.a["races"][2]["split_sha256"] = self.p["split_sha256"]
        self.a["races"][3]["family"] = self.p["family"]
        ref = challenger.recommend(self.p, self.a)
        self.assertEqual(ref["excluded"], 3)
        for i in [1, 2, 3]:
            self.a["races"][i]["scores"]["slow"][-1] = 1e5
        self.assertEqual(challenger.recommend(self.p, self.a), ref)
        self.p["scores"]["slow"].append(0.0001)
        with self.assertRaises(ValueError):
            challenger.recommend(self.p, self.a)

    def test_history_checks_and_one_vote_per_family(self):
        ref = challenger.recommend(self.p, self.a)
        self.a["races"].append(dict(self.a["races"][0], seed=999))
        self.assertEqual(
            challenger.recommend(self.p, self.a)["candidates"], ref["candidates"]
        )
        self.a["races"].append(deepcopy(self.a["races"][0]))
        with self.assertRaises(ValueError):
            challenger.recommend(self.p, self.a)
        self.a["races"].pop()
        self.a["races"][0]["scores"]["slow"][-1] = 0
        with self.assertRaises(ValueError):
            challenger.recommend(self.p, self.a)

    def test_both_pilots_and_related_sources(self):
        for step in (64, 256):
            for p, archive, _, _ in partners.inputs(step):
                self.assertFalse(
                    set(p["exclude"]) & {r["family"] for r in archive["races"]}
                )
                self.assertTrue(all(len(v) == 2 for v in p["scores"].values()))
            r = partners.assess(step)
            summary = r["summary"]
            self.assertEqual(summary["paired"]["misses"], 12 if step == 64 else 14)
            self.assertEqual(summary["top"]["misses"], 18 if step == 64 else 12)
            self.assertEqual(len(summary["paired"]["by_task"]), 19)
            self.assertEqual(r["qualifies"], step == 64)

    def test_advice_cannot_overwrite_saved_file(self):
        import argparse
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            seal.save(d / "pilot", self.p)
            pin = seal.save(d / "archive", self.a)
            parser = argparse.ArgumentParser()
            challenger.bind(parser.add_subparsers())
            opt = parser.parse_args(
                [
                    "challenger",
                    str(d / "pilot"),
                    "--history",
                    str(d / "archive"),
                    "--expect",
                    pin,
                    "--save",
                    str(d / "advice"),
                ]
            )
            with contextlib.redirect_stdout(io.StringIO()):
                challenger.main(opt)
                with self.assertRaises(FileExistsError):
                    challenger.main(opt)
                opt.expect = "0" * 64
                with self.assertRaises(ValueError):
                    challenger.main(opt)
