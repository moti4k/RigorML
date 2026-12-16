"""Cross-family trial ordering and its measurement boundary."""

import copy
import unittest
import numpy as np
import pandas as pd

from ml_system.trial_reader import recommend
from benchmarks.system.auto.lookup.tasks import folds, split, describe, MENU, TARGETS
from benchmarks.system.auto.lookup.readers import decode, views
from benchmarks.system.auto.lookup.review import choices, comparison


def profile(key, trait):
    return dict(dev=key, profile=dict(stats={"size": float(ord(key))}, traits=[trait]))


class Prior(unittest.TestCase):
    def setUp(self):
        self.menu = ["x", "y", "z"]
        self.rows = {}
        for name, trait, winner in [
            ("a", "common", "x"),
            ("b", "common", "x"),
            ("c", "rare", "y"),
        ]:
            self.rows[name] = dict(
                profile(name, trait),
                results={k: dict(loss=float(k != winner)) for k in self.menu},
            )
        self.q = {"d": profile("d", "rare"), "e": profile("e", "absent")}

    def test_graph_discloses_empty_matches(self):
        out = recommend(self.rows, self.q, self.menu, policy="graph")
        self.assertEqual(
            out["d"], dict(fallback=False, methods=["y", "x", "z"], sources=["c"])
        )
        self.assertTrue(out["e"]["fallback"])
        self.assertEqual(out["e"]["methods"], ["x", "y", "z"])
        self.assertEqual(
            recommend(self.rows, self.q, self.menu, policy="learned"),
            recommend(self.rows, self.q, self.menu, policy="learned"),
        )

    def test_exclusion_before_ranking(self):
        for q in (
            {"a": profile("g", "x")},
            {"g": profile("a", "x")},
            {"g": dict(profile("g", "x"), results={})},
        ):
            with self.assertRaises(ValueError):
                recommend(self.rows, q, self.menu)
        for external in ([[-1], []], [[0, 0], []], [[3], []], [[]]):
            with self.assertRaises(ValueError):
                recommend(
                    self.rows, self.q, self.menu, policy="external", orders=external
                )
        self.rows["b"]["results"]["x"]["loss"] = np.nan
        with self.assertRaises(ValueError):
            recommend(self.rows, self.q, self.menu)

    def test_group_integrity_and_audit_invariance(self):
        x = pd.DataFrame({"x": np.repeat(np.arange(60), 3)})
        g = x["x"].to_numpy()
        d = (x, g % 2, g)
        dev, test = split(d)
        self.assertFalse(set(dev[2]) & set(test[2]))
        for a, b in folds(dev, 3, 3902):
            self.assertFalse(set(dev[2][a]) & set(dev[2][b]))
        before = describe(dev)
        perturbed = x.copy()
        perturbed.loc[test[0].index, "x"] = 100
        self.assertEqual(
            before, describe((perturbed.loc[dev[0].index], dev[1], dev[2]))
        )

    def test_incomplete_or_duplicate_ballots(self):
        for r in ("linear,local", "linear,local,local", "foo,local,extra"):
            with self.assertRaises(ValueError):
                decode({"q0": r}, {"q0": {}}, MENU)
        with self.assertRaises(ValueError):
            views({"bank": {}, "queries": {}})

    def test_selection_only_uses_development(self):
        dev = {
            "linear": {"loss": 1},
            "boost": {"loss": 0.4},
            "lda": {"loss": 0.5},
            "extra": {"loss": 0},
        }
        self.assertEqual(choices(["linear", "boost", "lda"], dev), ("linear", "boost"))
        self.assertEqual(choices(["linear"], dev), ("linear", "linear"))
        base = [0.5] * len(TARGETS)
        v = copy.copy(base)
        v[0] = 0.6
        v[1] = 0.4
        s = comparison(v, base)
        self.assertEqual((s["wins"], s["ties"], s["losses"]), (1, 6, 1))
        with self.assertRaises(ValueError):
            comparison(v[:-1], base[:-1])


class Outline(unittest.TestCase):
    def test_expansion_is_bound_to_query_eligible_mechanisms_and_seed(self):
        from ml_system.readall import focus, outline

        rows = [
            dict(
                id=str(i),
                title="Title",
                mechanism=str(i),
                experiment="check",
                requires=[],
                conflicts=[],
            )
            for i in range(10)
        ]
        packet = outline("query", rows, 0)
        self.assertEqual(focus("query", rows, 0, packet, [8, 2]), [rows[7], rows[1]])
        for ids in ([0], [-1], [True], [11], [1, 1], []):
            with self.assertRaises(ValueError):
                focus("query", rows, 0, packet, ids)
        other = copy.deepcopy(rows)
        other[2]["mechanism"] = "changed"
        for q, bank, seed in (
            ("other", rows, 0),
            ("query", rows, 1),
            ("query", rows[1:], 0),
            ("query", other, 0),
        ):
            with self.assertRaises(ValueError):
                focus(q, bank, seed, packet, [2])
        packet["cards"][1][1] = "changed"
        with self.assertRaises(ValueError):
            focus("query", rows, 0, packet, [2])

    def test_published_orders(self):
        from benchmarks.system.auto.lookup.review import STUDY, summarize
        from benchmarks.system.auto.lookup.stress import replay

        lock = (STUDY / "lock").read_text().strip()
        results = summarize(STUDY, lock)
        self.assertEqual(len(results["methods"]), 12)
        self.assertEqual(results["methods"]["hierarchy"]["one"]["wins"], 6)
        for _, rows in replay(STUDY):
            self.assertEqual(
                rows["hierarchy"]["selected"], rows["data_only"]["selected"]
            )
