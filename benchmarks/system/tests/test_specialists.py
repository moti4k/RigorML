import json
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from ml_system.discovery import analyze
from ml_system.specialists import REGISTRY, evaluate_routes, route


TRAITS = ["time-order", "tabular-input", "supervised-regression"]


def trial(family, specialist="tabular", gain=.1, **fields):
    return {**dict(family=family, specialist=specialist, gain=gain, traits=TRAITS), **fields}


class SpecialistTests(unittest.TestCase):
    def test_static_registry_uses_development_structure(self):
        cases = {
            "general": ["unknown-name"],
            "retrieval": ["text-input", "query-groups"],
            "vision": ["image-input", "tabular-input"],
            "text": ["text-input", "tabular-input"],
            "temporal": ["time-order", "repeated-entities"],
            "grouped": ["repeated-entities", "numeric-input"],
            "tabular": ["numeric-input"],
        }
        self.assertEqual(set(cases), set(REGISTRY))
        for expected, traits in cases.items():
            selected = route(dict(traits=traits), mode="static")
            self.assertEqual(selected["specialist"], expected)
            self.assertTrue(all(selected[k] for k in ("reason", "models", "checks", "queries")))
            self.assertEqual(route(dict(traits=traits), mode="general")["specialist"], "general")
        with self.assertRaises(ValueError):
            route({}, mode="not-a-policy")

    def test_no_history_no_family_and_one_large_source_all_fall_back(self):
        live = dict(family="new", traits=TRAITS)
        rows = [trial("old", task_id=f"t{i}", seed=i) for i in range(25)]
        self.assertTrue(route(live)["fallback"])
        self.assertEqual(route(live, history=rows)["support"], 1)
        self.assertEqual(route(live, history=rows)["specialist"], "general")
        self.assertTrue(route(dict(traits=TRAITS), history=rows)["fallback"])
        self.assertTrue(route(dict(family="old", traits=[]), history=rows)["fallback"])

    def test_family_exclusion_context_filters_and_allowlisted_features(self):
        live = dict(family="Same", traits=TRAITS, budget=10, version="v1")
        records = [trial(f, budget=10, version="v1") for f in ("a", "b", "c")]
        actual = route(live, history=records)
        self.assertEqual(actual["specialist"], "tabular")
        self.assertEqual(actual["support"], 3)
        self.assertEqual(actual["static_candidate"], "temporal")
        noisy = [
            trial("  SAME ", task_id="other-project", gain=-1, budget=10, version="v1"),
            trial("other", gain=-1, budget=10000, version="v1"),
            trial("wrong-version", gain=-1, budget=10, version="v2"),
            trial("different", traits=["tabular-input", "image-input"], gain=-1, budget=10, version="v1"),
        ]
        for row in records:
            row.update(traits=[*row["traits"], "secret-name"], source_uri="private", parameters={"depth": 500})
        hidden = dict(live, gain=-1, target="z", options=["secret-name"], probe_gains={"temporal": 1})
        self.assertEqual(route(hidden, history=records + noisy), actual)
        self.assertNotIn("secret", json.dumps(actual))
        self.assertTrue(route(dict(live, version="v2"), history=records)["fallback"])

    def test_repeated_seeds_equal_family_weight_and_uncertain_choices(self):
        many = [trial("a", gain=1., seed=i) for i in range(30)]
        records = many + [trial("b", gain=-.5), trial("c", gain=-.5)]
        report = evaluate_routes(records)
        self.assertEqual(report["families"], 3)
        self.assertEqual(report["tasks"], 3)
        self.assertEqual(report["panels"], 32)
        self.assertEqual(report["specialists"]["tabular"]["mean_gain"], 0.)
        live = dict(family="outside", traits=TRAITS)
        self.assertTrue(route(live, history=records)["fallback"])
        close = [trial(f, k, v) for f in "abcd" for k, v in (("tabular", .1), ("temporal", .101))]
        self.assertTrue(route(live, history=close)["fallback"])
        tiny = [trial(f, gain=.003) for f in "abcd"]
        self.assertTrue(route(live, history=tiny)["fallback"])

    def test_held_family_does_not_affect_its_own_selection(self):
        rows = [trial(f) for f in "abc"] + [trial("d", task_id="d1"), trial("d", task_id="d2")]
        first = evaluate_routes(rows)
        rows[-1]["valid"] = False
        rows[-2]["gain"] = -.5
        after = evaluate_routes(rows)
        for before, current in zip(first["decisions"][-2:], after["decisions"][-2:]):
            lhs, rhs = [d["policies"]["learned"] for d in (before, current)]
            self.assertEqual(lhs["specialist"], rhs["specialist"])
            self.assertEqual(rhs["specialist"], "tabular")
            self.assertEqual(rhs["support"], 3)
        stats = after["policies"]["learned"]
        self.assertEqual(stats["wrong_assignments"], 2)
        self.assertEqual(stats["failures"], 1)
        self.assertEqual(stats["fallbacks"], 3)
        self.assertEqual(stats["family_gains"]["d"], -.75)
        self.assertEqual(stats["mean_gain"], -.75 / 4)

    def test_missing_counterfactual_blocks_mean_and_unknown_tasks_are_retained(self):
        records = [trial(f) for f in "abc"] + [
            trial("d", "temporal", .02), trial("unknown", "general", 0., traits=[])]
        result = evaluate_routes(records)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["panels"], 5)
        learned = result["policies"]["learned"]
        self.assertEqual(learned["missing"], 1)
        self.assertEqual(learned["coverage"], .8)
        self.assertIsNone(learned["mean_gain"])
        self.assertIsNone(learned["family_gains"]["d"])
        self.assertEqual(result["policies"]["general"]["ties"], 5)
        self.assertEqual(result["policies"]["static"]["missing"], 3)
        self.assertEqual(result["policies"]["static"]["fallbacks"], 1)
        self.assertNotIn("probe", result["policies"])

    def test_probe_is_distinct_from_final_gain_and_needs_complete_measurements(self):
        records = [trial("a", "temporal", -.2, probe_gain=.4),
                   trial("a", "tabular", .3, probe_gain=.1),
                   trial("b", "temporal", .3, probe_gain=.1),
                   trial("b", "tabular", -.3)]
        probe = evaluate_routes(records)["policies"]["probe"]
        self.assertEqual(probe["wrong_assignments"], 1)
        self.assertEqual(probe["fallbacks"], 1)
        self.assertAlmostEqual(probe["mean_gain"], -.1)
        selected = route(dict(traits=TRAITS, probe_gains={"tabular": .1, "temporal": .101}), mode="probe")
        self.assertTrue(selected["fallback"])

    def test_invalid_or_incomparable_evidence_is_rejected(self):
        for rows in (
            [], [trial("a"), trial("a")],
            [trial("a", task_id="shared"), trial("b", task_id="shared")],
            [trial("a"), trial("b", budget=10)],
            [trial("a"), trial("b", version="new")],
            [trial("a"), trial("a", "temporal", traits=["time-order"])],
            [trial("a", "vision")], [trial("a", gain=True)], [trial("a", gain=2)],
            [trial("a", probe_gain=np.nan)], [trial("a", gain=np.inf)], [trial("", gain=.2)],
            [trial("a", scope="test")], [trial("a", valid="yes")], [trial("a", "general", .1)],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate_routes(rows)

    def test_replay_measured_gains_from_development_only_fits(self):
        # Exercise the actual data -> traits -> held-family choice -> score path.
        # Small synthetic mechanisms are wiring checks, not a release benchmark.
        mechanisms = [lambda x: x ** 2, np.abs, lambda x: np.sin(x * 5),
                      lambda x: (x > 0).astype(float), lambda x: np.cos(x * 4)]
        rows = []
        with threadpool_limits(limits=1):
            for seed, mechanism in enumerate(mechanisms):
                rng = np.random.default_rng(seed)
                x = rng.uniform(-1, 1, 256)
                y = mechanism(x) + rng.normal(0, .01, len(x))
                frame = pd.DataFrame(dict(x=x, y=y, time=np.arange(len(x))))
                profile = analyze(frame.iloc[:192], target="y", metric="rmse", task="regression", time="time")
                models = dict(general=LinearRegression(), temporal=LinearRegression(),
                              tabular=DecisionTreeRegressor(max_depth=6, random_state=seed))
                losses = {}
                for name, model in models.items():
                    features = x[:, None] if name != "temporal" else np.column_stack([x, np.arange(len(x))])
                    model.fit(features[:192], y[:192])
                    losses[name] = np.mean((model.predict(features[192:]) - y[192:]) ** 2)
                for name in ("temporal", "tabular"):
                    gain = (losses["general"] - losses[name]) / (losses["general"] + losses[name])
                    rows.append(trial(f"mechanism-{seed}", name, float(gain), traits=profile["traits"],
                                      budget="one-fit", version="fixture-v1"))
        result = evaluate_routes(rows)
        policies = result["policies"]
        self.assertEqual(policies["general"]["mean_gain"], 0.)
        self.assertEqual(policies["learned"]["wins"], len(mechanisms))
        self.assertGreater(policies["learned"]["mean_gain"], policies["static"]["mean_gain"])
        self.assertEqual(result, evaluate_routes(reversed(rows)))


if __name__ == "__main__":
    unittest.main()
