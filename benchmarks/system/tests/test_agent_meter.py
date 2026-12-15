"""Cost claims use gross tokens and one context per solo arm."""

from copy import deepcopy
import unittest

from ml_system.auto import meter


def study():
    limits = dict(
        calls=2,
        tokens=220,
        output_tokens=20,
        wall_seconds_per_call=2,
        validation_panels=1,
        audit_panels=1,
        cpu_seconds_per_panel=4,
        wall_seconds_per_panel=6,
    )
    plan = dict(
        arms=["solo", "team"],
        limits=limits,
        model="m",
        effort="high",
        metrics={"r": "rmse"},
        profile="0" * 64,
    )

    def call(k, thread, cumulative):
        n = 1 + k if cumulative else 1
        usage = dict(
            input_tokens=100 * n,
            cached_input_tokens=80 * n,
            output_tokens=10 * n,
            reasoning_output_tokens=2 * n,
        )
        score = dict(
            stage="audit" if k else "check", source="f" * 64, r=dict(cpu_s=0.5, elapsed_s=0.7, score=1.0)
        )
        return dict(
            round=k,
            model="m",
            effort="high",
            profile=plan["profile"],
            thread=thread * 64,
            seconds=2,
            usage=usage,
            prompt="e" * 64,
            source=score["source"],
            evaluation=score,
        )

    return plan, dict(
        registration=meter.digest(plan),
        arms={
            "solo": [call(0, "a", True), call(1, "a", True)],
            "team": [call(0, "b", False), call(1, "c", False)],
        },
    )


class AgentMeterTest(unittest.TestCase):
    def setUp(self):
        self.plan, self.record = study()
        self.start = meter.digest(self.plan)

    def audit(self):
        return meter.audit(self.plan, self.record, self.start)

    def test_cumulative_vs_fresh(self):
        costs = self.audit()
        self.assertTrue(costs["comparable"])
        self.assertEqual(costs["arms"]["solo"]["threads"], 1)
        self.assertEqual(costs["arms"]["team"]["threads"], 2)
        for a in costs["arms"].values():
            self.assertEqual(
                (a["tokens"], a["cached_input_tokens"], a["reasoning_output_tokens"]), (220, 160, 4)
            )
            self.assertEqual((a["cpu_seconds"], a["worker_seconds"], a["calls"]), (1.0, 1.4, 2))

    def test_hidden_costs_and_abandoned_attempts(self):
        solo = self.record["arms"]["solo"]
        solo[-1]["usage"]["output_tokens"] += 1
        solo[-1]["seconds"] = 2.01
        solo[0]["evaluation"]["r"]["elapsed_s"] = 7
        first = self.audit()
        self.assertFalse(first["comparable"])
        self.assertEqual(first["arms"]["solo"]["issues"], ["token budget", "turn time", "worker time"])
        solo.pop()
        self.assertIn("incomplete", self.audit()["arms"]["solo"]["issues"])
        solo[0].pop("usage")
        solo[0]["failure"] = "timeout"
        self.assertIn("unknown token use", self.audit()["arms"]["solo"]["issues"])

    def test_reject_cross_arm_reuse_mismatches_and_reset(self):
        for k, v in (
            ("thread", "b" * 64),
            ("profile", "c" * 64),
            ("round", 0),
            ("model", "different"),
            ("source", "a" * 64),
            ("seconds", float("nan")),
            ("effort", "low"),
        ):
            with self.subTest(field=k), self.assertRaises(ValueError):
                copy = deepcopy(self.record)
                copy["arms"]["solo"][1][k] = v
                meter.audit(self.plan, copy, self.start)
        for k, v in (
            ("input_tokens", 90),
            ("cached_input_tokens", 181),
            ("reasoning_output_tokens", 15),
            ("output_tokens", True),
        ):
            with self.subTest(field=k), self.assertRaises(ValueError):
                copy = deepcopy(self.record)
                copy["arms"]["solo"][1]["usage"][k] = v
                meter.audit(self.plan, copy, self.start)
        self.plan["limits"]["tokens"] += 1
        with self.assertRaisesRegex(ValueError, "registration"):
            self.audit()

    def test_failed_checks_retained_and_failed_finals_ineligible(self):
        steps = self.record["arms"]["team"]
        for k in (0, 1):
            task = steps[k]["evaluation"]["r"]
            task.pop("score")
            task["failure"] = "invalid"
            self.assertEqual(self.audit()["comparable"], k == 0)
            self.assertEqual(self.audit()["arms"]["team"]["failures"], k + 1)
        steps[0]["evaluation"]["stage"] = "audit"
        with self.assertRaisesRegex(ValueError, "audit"):
            self.audit()

    def test_spurious_extra_turn_or_missing_arm(self):
        self.record["arms"]["team"].append(self.record["arms"]["team"][-1])
        with self.assertRaisesRegex(ValueError, "retries"):
            self.audit()
        del self.record["arms"]["team"]
        with self.assertRaisesRegex(ValueError, "each registered"):
            self.audit()

    def test_registered_comparison(self):
        from benchmarks.system.auto.roles.review import inspect, paired, predictions

        key = "6e2f22cfe5758da8e55f697f449bc6d52b8331f049056e7acd3b86eb65a78a5d"
        plan, record, budget = inspect(key)
        self.assertEqual(
            budget["receipt"], "e9e08759889827058684600f76f5a42a50c7b0e734b290098359df05d6a76dd9"
        )
        self.assertEqual([budget["arms"][arm]["tokens"] for arm in plan["arms"]], [34220, 36071, 35584])
        preds = predictions(plan)
        result = paired(plan, record, preds)
        self.assertGreater(result["A"]["solo_to_team"]["interval95"][0], 0.0)
        self.assertLess(result["B"]["solo_to_team"]["interval95"][1], 0.0)
        self.assertEqual(result["B"]["plain_to_solo"]["decision"], "uncertain")
        preds["B", "team"][0] = 0.97
        with self.assertRaisesRegex(ValueError, "disagrees"):
            paired(plan, record, preds)
