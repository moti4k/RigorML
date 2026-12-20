"""The observation clock applies to features, training labels and every lead."""

import unittest
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from ml_system.auto import boost_study as model


class Clocks(unittest.TestCase):
    def test_strict_feature_and_fit_boundaries(self):
        y = np.arange(1200, dtype=float)
        for wait in (0, 1, 12, 24, 25, 167, 193):
            cutoff = len(y) - wait
            for lead, partial in product((False, True), repeat=2):
                _, x, positions, _, h = model._design(
                    y, period=24, delay=wait, lead_lags=lead, partial_fit=partial
                )
                latest = cutoff - 1 if partial else cutoff // 24 * 24 - 1
                self.assertEqual(positions[-h - 1], latest)
                self.assertTrue((positions[:-h] < cutoff).all())
                origins = positions // h * h
                self.assertTrue((x[:, 6] < origins - wait).all())
                self.assertTrue((x[:, 7] == x[:, 6] - h).all())
                if lead:
                    self.assertTrue((x[:, 6] + h >= origins - wait).all())
        for key in ("lead_lags", "partial_fit"):
            with self.assertRaises(ValueError):
                model._design(y, period=24, **{key: 1})

    def test_negative_controls(self):
        y = np.arange(1200, dtype=float)
        for wait in (0, 24, 96):
            plain = model._design(y, period=24, delay=wait)
            for lead, partial in product((False, True), repeat=2):
                new = model._design(
                    y, period=24, delay=wait, lead_lags=lead, partial_fit=partial
                )
                for k in (1, 2):
                    np.testing.assert_array_equal(new[k], plain[k])
                for name in plain[3]:
                    np.testing.assert_array_equal(new[3][name], plain[3][name])

    def test_unavailable_values_do_not_change_forecasts(self):
        original = np.sin(np.arange(400) / 17)
        other = original.copy()
        other[-5:] = 99999
        with threadpool_limits(limits=1):

            def run(x):
                return model.forecast(
                    x, period=8, delay=5, lead_lags=True, partial_fit=True
                )

            a, b = run(original), run(other)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])


class MatchedDelay(unittest.TestCase):
    def setUp(self):
        import json
        from benchmarks.system.auto.decisions import clocks, study

        self.pack = json.loads((clocks.HERE / "clocks" / "long275.json").read_bytes())
        self.immediate = clocks.unpack(self.pack, "matched")
        self.late = clocks.unpack(self.pack, "1")
        self.names = study.PANELS["long275"]

    def audit(self):
        from ml_system.auto.lag_audit import compare

        return compare(self.immediate, self.late, self.names, 8, 7, projection=True)

    def test_mismatch_and_clocks(self):
        from copy import deepcopy

        template = self.late
        for key, bad in [
            ("origin", 5),
            ("start_utc", ""),
            ("leads", [2]),
            ("available_before", 2),
        ]:
            self.late = deepcopy(template)
            self.late["folds"][0][key] = bad
            with self.assertRaises(ValueError):
                self.audit()
        for key in ["data_sha256", "code_sha256", "versions", "metric"]:
            self.late = deepcopy(template)
            self.late[key] = "unmatched"
            with self.assertRaises(ValueError):
                self.audit()

    def test_score_only_and_refit_are_different(self):
        from benchmarks.system.auto.decisions import clocks

        r = self.audit()
        self.assertEqual(r["score_wait_blocks"], 1)
        self.assertEqual(r["initially_resolved"], 7)
        self.assertEqual(r["rows"], 1340)
        self.assertGreater(r["policies"]["half"]["relative_percent"], 3)
        for name in ("fixed", "expanding", "rolling"):
            p = r["policies"][name]
            self.assertAlmostEqual(
                p["change"], p["refit_component"] + p["choice_component"]
            )
        self.late = clocks.unpack(self.pack, "24")
        other = self.audit()
        self.assertEqual(
            other["policies"]["half"]["score_only"], r["policies"]["half"]["score_only"]
        )
        self.assertGreater(other["policies"]["half"]["relative_percent"], 12)
        self.names = [*self.names, "past_blend"]
        with self.assertRaises(ValueError):
            self.audit()

    def test_archive_and_matched_evidence(self):
        from benchmarks.system.auto.decisions import clocks

        result = clocks.evaluate("long275", self.pack)
        self.assertEqual(result["partial"], self.pack["analysis"])
        self.assertTrue(
            all(r["change"] == 0 for r in result["delay"]["0"]["policies"].values())
        )
        self.assertLess(
            result["partial"]["1"]["arms"]["lead"]["linear_mean"]["omission_change"][1],
            0,
        )
        self.pack["studies"]["1-lead"]["card"]["partial_fit"] = True
        with self.assertRaises(ValueError):
            clocks.partial(self.pack, 1)
