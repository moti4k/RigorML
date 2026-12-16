"""Protect time order, rejection of stale trials, and replay the published decision."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmarks.system.auto.interactions import study, revision
from ml_system.auto import (
    adjustment,
    interaction_trial as trial,
    interactions as m,
    seal,
)


class Interactions(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(614)
        self.y = rng.normal(size=120)
        self.f = rng.normal(size=(120, 4))
        self.y[13:21] = np.nan

    def test_one_step_and_missing_clock(self):
        a = m.signals(self.f, self.y, 7)
        self.assertEqual(a["directions"]["feedback"][14], 0)
        self.assertEqual(a["states"]["diversity"][14], 0)
        for t in (7, 19, 21, 24, 80, 119):
            # Target at t has not arrived yet, and no later forecasts exist.
            past = self.y[: t + 1].copy()
            past[-1] = np.nan
            b = m.signals(self.f[: t + 1], past, 7)
            for k in ("directions", "states"):
                for key, v in a[k].items():
                    self.assertAlmostEqual(v[t - 7], b[k][key][-1])
            self.assertAlmostEqual(
                a["directions"]["season"][t - 7],
                self.y[t - 7] - self.f[t - 7].mean()
                if np.isfinite(self.y[t - 7])
                else 0.0,
            )
            points = self.f[t - 7 : t + 1]
            centered = points - points.mean(axis=1, keepdims=True)
            distance = min(np.linalg.norm(centered[-1] - v) / 2 for v in centered[:-1])
            self.assertAlmostEqual(distance, a["states"]["novelty"][t - 7])

    def test_joint_does_not_peek_at_future(self):
        a = m.signals(self.f, self.y, 7)
        f = self.f.copy()
        f[81:] += 1e6
        y = self.y.copy()
        y[80:] *= -123
        b = m.signals(f, y, 7)
        s = m.search(a, self.y[7:], 48, 70)
        self.assertEqual(len(s), 30)
        self.assertEqual(s, m.search(b, y[7:], 48, 70))
        for pair in s:
            ra = m.panel(a, self.y[7:], 48, pair)
            rb = m.panel(b, y[7:], 48, pair)
            for key, vals in ra["arms"].items():
                np.testing.assert_allclose(vals[:74], rb["arms"][key][:74])
            self.assertEqual(
                adjustment.calibrate(ra, self.y[7:], 48, 70, 7),
                adjustment.calibrate(rb, y[7:], 48, 70, 7),
            )
            report = m.diagnose(ra, self.y[7:], slice(70, None))
            self.assertAlmostEqual(
                sum(report[k]["gain_sum"] for k in ("large", "rest")),
                43 * (report["mse"]["add"] - report["mse"]["joint"]),
            )

    def test_unseen_external_signal_and_tie(self):
        extra = np.arange(120.0)
        a = m.signals(
            self.f,
            self.y,
            7,
            directions={"external": extra},
            states={"veto": np.ones(120)},
        )
        self.assertEqual(len(m.search(a, self.y[7:], 48, 70)), 42)
        run = m.panel(a, self.y[7:], 48, ("external", "veto"))
        self.assertEqual(run["beta"], 0)
        weights = adjustment.calibrate(run, self.y[7:], 48, 70, 7)
        self.assertEqual(set(weights.values()), {0.0})
        self.assertTrue(
            np.array_equal(
                adjustment.apply(run, weights)["regional"], run["arms"]["add"]
            )
        )
        with self.assertRaises(ValueError):
            m.signals(self.f, self.y, 7, directions={"season": extra})

    def test_sign_and_calibration(self):
        a = np.zeros(6)
        delta = np.array([1.0, 2.0, -1.0, -2.0, 0.0, 4.0])
        errors = np.array([2.0, 0.5, 1.0, -1.0, 1.0, np.nan])
        r = dict(
            arms=dict(add=a, joint=delta),
            cutoff=1.0,
            beta=0.5,
            fit_mse=1.0,
            pair=["a", "b"],
        )
        report = m.diagnose(r, errors, slice(None))
        self.assertEqual(report["missing"], 1)
        for name in ("helped", "inactive", "wrong"):
            self.assertEqual(report["rest"]["by_error"][name], 1)
        for name in ("overshoot", "tie"):
            self.assertEqual(report["large"]["by_error"][name], 1)
        coeff = adjustment.calibrate(r, errors, 0, 5, 2)
        self.assertAlmostEqual(coeff["global"], 0.4)
        self.assertAlmostEqual(coeff["large"], (3 + 4 * 0.4) / 12)
        self.assertAlmostEqual(coeff["rest"], (1 + 4 * 0.4) / 6)

    def test_private_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / name for name in ("past", "later", "ticket", "report")]
            past, later, ticket, out = paths
            head = "tick,target,p1,p2,p3,p4\n"
            lines = [
                ",".join(map(str, [i, y, *f])) + "\n"
                for i, (y, f) in enumerate(zip(self.y, self.f))
            ]
            past.write_text(head + "".join(lines[:90]))
            later.write_text(head + "".join(lines[90:]))
            receipt = trial.propose(past, ticket, 7, 60)["receipt"]
            with self.assertRaises(ValueError):
                trial.review(past, later, ticket, "bad", out)
            result = trial.review(past, later, ticket, receipt, out)
            events = seal.load(out, result["receipt"])["events"]
            self.assertEqual([r["tick"] for r in events], list(range(90, 120)))
            with self.assertRaises(FileExistsError):
                trial.review(past, later, ticket, receipt, out)
            later.write_text(head + "".join(lines[89:]))
            with self.assertRaises(ValueError):
                trial.review(past, later, ticket, receipt, out)
            past.write_text(head + "".join(lines[:89]))
            with self.assertRaises(ValueError):
                trial.review(past, later, ticket, receipt, out)

    def test_second_trial_must_move_past_reviewed_ticks(self):
        with tempfile.TemporaryDirectory() as d:
            past, later, ticket, out, child, next_file, last = [
                Path(d) / name
                for name in (
                    "past",
                    "later",
                    "ticket",
                    "report",
                    "child",
                    "next",
                    "last",
                )
            ]
            head = "tick,target,p1,p2,p3,p4\n"
            lines = [
                ",".join(map(str, [i, y, *f])) + "\n"
                for i, (y, f) in enumerate(zip(self.y, self.f))
            ]
            past.write_text(head + "".join(lines[:80]))
            later.write_text(head + "".join(lines[80:100]))
            rec = trial.propose(past, ticket, 7, 60)["receipt"]
            first = trial.review(past, later, ticket, rec, out)
            args = dict(
                after=out,
                receipt=first["receipt"],
                reason="Check whether spread can replace the selected state.",
            )
            with self.assertRaises(ValueError):
                trial.propose(past, child, 7, 70, **args)
            past.write_text(head + "".join(lines[:100]))
            child_id = trial.propose(
                past, child, 7, 80, ("feedback", "spread"), **args
            )["receipt"]
            with self.assertRaises(ValueError):
                trial.review(past, later, child, child_id, last)
            next_file.write_text(head + "".join(lines[100:]))
            audit = trial.review(past, next_file, child, child_id, last)
            self.assertEqual(audit["parent"]["through"], 99)
            self.assertEqual(audit["parent"]["review"], first["receipt"])
            self.assertEqual(
                seal.load(last, audit["receipt"])["events"][0]["tick"], 100
            )

    def test_forecasters_use_only_observable_rows(self):
        y = self.y.copy()
        f = study.forecasts(y, 7)
        for i, row in enumerate(f):
            v = y[: i + 14].copy()
            for j in np.flatnonzero(np.isnan(v)):
                v[j] = v[j - 1]
            np.testing.assert_allclose(
                row, [v[-1], v[-7], v[-7:].mean(), 2 * v[-7:].mean() - v[-14:-7].mean()]
            )

    def test_locked_decisions_and_counts(self):
        here = study.HERE
        first = json.loads((here / "results.json").read_bytes())
        lock = seal.load(here / "choice.json", first["choice"])
        self.assertEqual(lock["selected"], ["season", "novelty"])
        self.assertEqual(len(lock["scores"]), len(m.PAIRS))
        self.assertEqual(set(tuple(r["pair"]) for r in lock["scores"]), set(m.PAIRS))
        self.assertEqual(len(lock["development"]), 108)
        self.assertFalse(first["meets_bar"])
        for panel in first["panels"].values():
            self.assertEqual(study.digest(panel["records"]), panel["summary"])
            for r in panel["records"]:
                self.assertEqual(r["pair"], lock["selected"])
                n = r["large"]["n"] + r["rest"]["n"]
                np.testing.assert_allclose(
                    (r["large"]["gain_sum"] + r["rest"]["gain_sum"]) / n,
                    r["mse"]["add"] - r["mse"]["joint"],
                    rtol=1e-6,
                    atol=1e-10,
                )
        second = json.loads((here / "second.json").read_bytes())
        self.assertFalse(second["meets_bar"])
        self.assertEqual(second["source"], lock["version"])
        for panel in second["panels"].values():
            for key in revision.METRICS:
                v = [
                    (r["mse"][key] - r["mse"]["regional"]) / r["fit_mse"]
                    for r in panel["records"]
                ]
                self.assertAlmostEqual(
                    float(np.median(v)), panel["summary"][key]["median"]
                )
                self.assertEqual(sum(x > 0 for x in v), panel["summary"][key]["wins"])
        for path in (
            study.__file__,
            m.__file__,
            here / "sources.json",
            here / "PROTOCOL.md",
            revision.__file__,
            adjustment.__file__,
            here / "REVISION.md",
            here / "transfer.json",
        ):
            p = Path(path)
            expected = {**lock["version"], **second["additional"]}
            self.assertEqual(
                expected.get(p.name, expected["module"]),
                hashlib.sha256(p.read_bytes()).hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
