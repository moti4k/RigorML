import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.auto import boost_study as b


class BoostStudy(unittest.TestCase):
    def setUp(self):
        scope = threadpool_limits(limits=1)
        self.addCleanup(scope.restore_original_limits)

    def test_portable_group_allocation(self):
        group = np.repeat(np.arange(100), 2)

        def assignment(ids):
            cuts = list(b.balanced(ids, 4))
            seen = np.zeros(len(ids), dtype=int)
            owner = {}
            for i, (fit, valid) in enumerate(cuts):
                self.assertEqual(len(valid), 50)
                self.assertFalse(set(ids[fit]) & set(ids[valid]))
                seen[valid] += 1
                owner.update({k: i for k in ids[valid]})
            self.assertTrue(np.all(seen == 1))
            return owner

        self.assertEqual(assignment(group), assignment(group[::-1]))
        self.assertEqual(b.row_hash(group), b.row_hash(group.astype(">i4")))
        with self.assertRaises(ValueError):
            list(b.balanced(group, 101))

    def test_preflight_even_for_last_fold_and_legacy_reports(self):
        x = pd.DataFrame(dict(x=np.arange(128), y=np.arange(128) % 4))
        card = dict(task="regression", features=["x"], target="y")
        ref = dict(b.run(x, card), data_sha256="fixed")
        b.check_splits(ref, x, card, {}, "fixed")
        with patch.object(b, "table") as fit:
            for field in ("fit_sha256", "valid_sha256"):
                original = ref["folds"][-1].pop(field)
                with self.assertRaisesRegex(ValueError, "fold 3"):
                    b.run(x, card, reference=ref, data_sha256="fixed")
                ref["folds"][-1][field] = original
            with self.assertRaisesRegex(ValueError, "CSV"):
                b.run(x, card, reference=ref, data_sha256="changed")
            with self.assertRaisesRegex(ValueError, "fold 0"):
                b.run(x.iloc[::-1], card, reference=ref, data_sha256="fixed")
            fit.assert_not_called()

    def test_feature_clock_including_late_reports(self):
        y = np.arange(360, dtype=float)
        for delay in (0, 1, 7, 30):
            for h in (1, 4, 8):
                ix = np.array([180, 260])
                rows, indices, anchors = b._rows(y, ix, 8, 2, h, delay)
                for j, origin in enumerate(ix):
                    changed = y.copy()
                    changed[origin - delay :] = -10000
                    x, q, v = b._rows(changed, np.array([origin]), 8, 2, h, delay)
                    where = slice(j * h, (j + 1) * h)
                    np.testing.assert_array_equal(rows[where], x)
                    np.testing.assert_array_equal(indices[where], q)
                    for key in v:
                        np.testing.assert_array_equal(anchors[key][where], v[key])

    def test_delayed_labels_do_not_change_forecast(self):
        y = np.sin(np.arange(154) / 6)
        cfg = dict(period=6, cycle=3, horizon=6, delay=5)
        first = b.forecast(y, **cfg)
        y[-5:] = 1e6
        second = b.forecast(y, **cfg)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])

    def test_delayed_blend(self):
        history = [(9, 8, 8), (13, -7, 8)]
        self.assertEqual(b._blend(history, 8), 0.5)
        self.assertEqual(b._blend(history, 9), 0.75)
        self.assertLess(b._blend(history, 13), 0.5)
        self.assertEqual(b._blend([(1, 0, 0)], 1), 0.5)

    def test_missing_ticks_and_weighting(self):
        y = np.arange(100, dtype=float)
        y[-2] = np.nan
        r = b.series(y, period=4, cycle=2, folds=2, delay=1)
        self.assertEqual([x["rows"] for x in r["folds"]], [4, 3])
        self.assertEqual([x["hist_weight"] for x in r["folds"]], [0.5, 0.5])
        a, z = [x["scores"]["hist"] for x in r["folds"]]
        self.assertAlmostEqual(
            r["pooled"]["hist"], np.sqrt((4 * a * a + 3 * z * z) / 7)
        )
        np.testing.assert_allclose(r["sensitivity"]["hist"]["omitted_rmse"], [z, a])

    def test_sparse_grid_rejected(self):
        data = pd.DataFrame(dict(t=["2020-01-01", "2020-01-03"], y=[1, 2]))
        with self.assertRaisesRegex(ValueError, "regular"):
            b.run(
                data,
                dict(task="series", time="t", target="y", period=1, step_seconds=86400),
            )

    def test_fold_local_categories(self):
        a = pd.DataFrame(dict(foo=["a", "b", None], empty=[None] * 3))
        z = pd.DataFrame(dict(foo=["a", "c", None], empty=["a", None, None]))
        x, q, cols, unseen = b._encode(a, z, ["foo", "empty"])
        self.assertEqual(cols, ["f0"])
        self.assertEqual(unseen, {"foo": 1, "empty": 1})
        self.assertEqual(x.shape, (3, 1))
        self.assertEqual(q.iloc[:, 0].isna().tolist(), [False, True, True])

    def test_forward_split_preserves_ties(self):
        x = pd.DataFrame(dict(t=np.repeat(np.arange(8), 10)))
        for fit, valid in b._splits(x, 4, None, x.t):
            self.assertLess(x.t.iloc[fit].max(), x.t.iloc[valid].min())
        x["feature"] = np.arange(80) % 4
        x["later"] = [None] * 40 + ["new"] * 40
        x["y"] = np.arange(80) % 2
        report = b.table(
            x,
            target="y",
            classification=True,
            features=["feature", "later"],
            categorical=["later"],
            time=x.t,
        )
        self.assertEqual(report["folds"][0]["empty_fit"], ["later"])
        self.assertEqual(report["folds"][0]["unseen"]["later"], 10)
        self.assertEqual(report["metric"], "log_loss")

    def test_split_excludes_duplicates(self):
        X = pd.DataFrame(dict(a=np.repeat(np.arange(12), 2)))
        for fit, valid in b._splits(X, 4, None, None):
            self.assertFalse(set(X.a[fit]) & set(X.a[valid]))
        with self.assertRaises(ValueError):
            b.table(X, target="a", features=["a"])
        with self.assertRaises(ValueError):
            b.series(np.arange(300), period=24, cycle=2, horizon=12, stride=8)

    def test_update_uses_only_complete_history_for_zero_event(self):
        y = np.tile([1.0, 2.0, 3.0, 4.0], 30)
        y[:12] = [0, 0, 0, 0, 0, 0, 1, 0, 0, np.nan, 0, 0]
        original = np.arange(4, dtype=float)

        def run(first):
            return b.update(y, first, period=4, cycle=2, original=original)

        result, meta = run(0)
        self.assertEqual((meta["prior_zero"], meta["prior_active"]), (2, 1))
        np.testing.assert_allclose(result["zero_gate"], original[1:] * 2 / 3)
        for first in (2, np.nan):
            changed, m = run(first)
            self.assertEqual(m["first_missing"], bool(np.isnan(first)))
            for key in ("original", "refit"):
                np.testing.assert_array_equal(changed[key], result[key])
            np.testing.assert_array_equal(changed["zero_gate"], original[1:])
        with self.assertRaises(ValueError):
            run(-1)

    def test_separate_issue_and_score_rows(self):
        y = np.arange(120, dtype=float)
        y[-3:] = np.nan
        result = b.series(y, period=4, cycle=2, folds=2, refresh=True)
        other = b.series(y, period=4, cycle=2, folds=2)
        self.assertEqual(result["pooled"], other["pooled"])
        after = result["after_first"]
        self.assertEqual(after["skipped_empty"], 1)
        self.assertEqual(after["folds"][0]["origin"], 113)
        self.assertEqual(after["folds"][0]["rows"], 3)
        with self.assertRaises(ValueError):
            b.series(y, period=4, cycle=2, folds=2, delay=1, refresh=True)

    def test_explicit_category_order(self):
        x = pd.DataFrame(
            dict(
                grade=np.tile(["B", "C", "A"], 60),
                x=np.arange(180),
                y=np.arange(180) % 3,
            )
        )
        opts = dict(target="y", features=["grade", "x"], categorical=["grade"], folds=2)
        scores = b.table(x, orders={"grade": ["A", "B", "C"]}, **opts)["pooled"]
        self.assertEqual(scores["domain_order"], scores["ordinal"])
        with self.assertRaises(ValueError):
            b.table(x, orders={"grade": ["C", "B"]}, **opts)

    def test_recent_window_respects_ties_and_normalizes(self):
        full, recent = b._priors(
            np.array([0, 1, 1, 0, 1]), np.array([2, 4, 4, 1, 3]), 1
        )
        np.testing.assert_allclose(full, [3 / 7, 4 / 7])
        np.testing.assert_allclose(recent, [1 / 4, 3 / 4])
        p = b._adjust(np.array([full, [0.25, 0.75]]), full, recent)
        np.testing.assert_allclose(p[0], recent)
        np.testing.assert_allclose(p.sum(axis=1), [1, 1])

    def test_prior_does_not_observe_scoring_rows(self):
        x = pd.DataFrame(
            dict(t=np.arange(120), x=np.arange(120) % 7, y=np.arange(120) % 3 == 0)
        )
        opts = dict(
            task="classification",
            time="t",
            target="y",
            features=["x"],
            folds=2,
            recent_ticks=10,
        )
        before = b.run(x, opts)["folds"][0]
        x.loc[60:89, "y"] = True
        after = b.run(x, opts)["folds"][0]
        for k in ("full_prior", "recent_prior"):
            self.assertEqual(before[k], after[k])
        self.assertNotEqual(before["actual_share"], after["actual_share"])
        opts.pop("time")
        with self.assertRaises(ValueError):
            b.run(x, opts)

    def test_matched_sensitivity(self):
        blocks = [
            (dict(rows=1), dict(hist=np.array([x]), ridge=np.array([y])))
            for x, y in [(100, 1), (4, 9), (4, 9)]
        ]
        report = b._report(blocks)
        comp = report["comparisons"][0]
        self.assertEqual((comp["wins"], comp["ties"], comp["losses"]), (1, 0, 2))
        self.assertLess(comp["change"], 0)
        self.assertEqual(comp["omitted_change"][1], 1)
        self.assertIsNone(b._report(blocks[:1])["comparisons"][0]["omitted_change"])

    def test_optional_plan_preserves_task(self):
        import json
        from pathlib import Path
        from ml_system.auto.project import plan

        base = Path(__file__).resolve().parents[3]
        card = json.loads((base / "examples/arena/card.json").read_bytes())
        for domain in ("table", "forecast"):
            card["domain"] = domain
            if domain == "forecast":
                card["contract"] = dict(
                    task="regression",
                    metric="rmse",
                    target="demand",
                    split="time",
                    time="t",
                    gap=1,
                    series="key",
                )
            output = plan(card)
            self.assertEqual(output["contract"], card["contract"])
            self.assertIn("boost-study", output["boost_review"]["command"])
