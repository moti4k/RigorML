"""Replays and adversarial examples for feed cadence and apparent execution."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from ml_system import arrival_clock as ac, tape_audit as ta, trading
from ml_system.auto import overflow as of
from ml_system.auto.seal import sha

BASE = Path(__file__).resolve().parents[1] / "auto"
E = BASE / "event_depth"
F = BASE / "launch_clock"


class Tape(unittest.TestCase):
    def setUp(self):
        self.obj = json.loads((E / "example.json").read_bytes())

    def test_exact_receipt_and_tie(self):
        r = trading.run(SimpleNamespace(file=E / "example.json", action="tape-audit"))[
            "result"
        ]
        self.assertEqual(r["first"], "aggressor")
        self.assertEqual(r["event"]["prints"], 3)
        self.assertEqual(r["event"]["bid"]["aggressor"]["volume"], 15)
        self.assertTrue(r["event"]["bid"]["aggressor"]["cleared"])
        self.assertFalse(r["event"]["bid"]["resting"]["alone"])
        self.assertTrue(r["received"]["bid"]["aggressor"]["partial"])
        self.assertFalse(r["received"]["bid"]["aggressor"]["cleared"])
        self.assertAlmostEqual(r["snapshot"]["buy"]["vwap"], 0.464)
        self.assertEqual(r["snapshot"]["buy"]["marginal"], 0.47)
        self.obj["prints"].append(["demo-up", "E", 1100, 1100, 46, 5, "BUY"])
        self.assertEqual(ta.audit(self.obj)["first"], "ambiguous")

    def test_print_through_does_not_clear_and_book_is_finite(self):
        obj = dict(self.obj, prints=self.obj["prints"][1:2], quantity=100)
        r = ta.audit(obj)
        self.assertTrue(r["event"]["bid"]["touch"])
        self.assertFalse(r["event"]["bid"]["exact"])
        self.assertFalse(r["event"]["bid"]["aggressor"]["alone"])
        self.assertEqual(r["first"], "missing")
        self.assertFalse(r["snapshot"]["buy"]["complete"])
        self.assertEqual(r["snapshot"]["buy"]["displayed_units"], 12)

    def test_reject_ambiguous_units_identity_prices_and_clocks(self):
        row = self.obj["prints"][0]
        for bad in [
            dict(quantity=True),
            dict(delay_ms=-1),
            dict(scale=46),
            dict(close_ms=1600),
            dict(bids=[[46, 1]]),
            dict(asks=[[46, 1], [46, 2]]),
            dict(prints=[row, row]),
            dict(prints=[["other", *row[1:]]]),
            dict(prints=[[*row[:3], 1099, *row[4:]]]),
        ]:
            with self.subTest(case=bad), self.assertRaises(ValueError):
                ta.audit(dict(self.obj, **bad))

    def test_registered_counts(self):
        obj = json.loads((E / "results.json").read_bytes())
        self.assertEqual(obj["protocol"], sha(E / "PROTOCOL.md"))
        cells = 0
        for h in obj["halves"]:
            self.assertEqual(h["valid"] + sum(h["skipped"].values()), 144)
            self.assertEqual(h["valid"], sum(h["first"].values()))
            for name, r in h["scenarios"].items():
                for side in ["ask", "bid"]:
                    for convention in ["aggressor", "resting"]:
                        for key in ["event", "received"]:
                            x = r[key][side]
                            q = x[convention]
                            self.assertTrue(
                                h["valid"]
                                >= x["touch"]
                                >= x["exact"]
                                >= q["compatible"]
                                >= q["alone"]
                                >= q["cleared"]
                            )
                            if name == "250ms-5" and key == "event":
                                self.assertLess(2 * q["cleared"], x["touch"])
                            cells += 1
                        self.assertLessEqual(
                            r["received"][side][convention]["cleared"],
                            r["event"][side][convention]["cleared"],
                        )
        other = json.loads((E / "sign.json").read_bytes())
        self.assertEqual(
            (cells, other["cells"], other["plan"]), (64, 64, sha(E / "SIGN.md"))
        )


class Arrival(unittest.TestCase):
    def test_ties_and_empty_prefix(self):
        c = np.array([100, 100, 120100, 120101, 120101])
        d = np.array([100, 120100])
        np.testing.assert_array_equal(ac.pressure(c, d, 120000, 2), [False, True])
        self.assertEqual(ac.windows(c, d)[0][:, 0].tolist(), [2, 1])
        self.assertEqual(ac.windows(c, d, 101)[0][:, 0].tolist(), [0, 2])
        for bad in [[True], [1.2], [-1], [], [2**63]]:
            with self.assertRaises(ValueError):
                ac.clock(bad)

    def test_future_and_unavailable_arrivals(self):
        d = np.array([600000, 620000])
        a = np.arange(100, 590001, 100)
        x = of.views(a, d, 30000)
        y = of.views(np.r_[a, 590001, 600000, 620000, 700000], d, 30000)
        for k in of.NAMES:
            np.testing.assert_array_equal(x[k], y[k])
            self.assertTrue(np.isfinite(x[k]).all())
        shifted = of.views(a + 10, d, 20000)
        np.testing.assert_array_equal(x["spans"][:, -4:], shifted["spans"][:, -4:])

    def test_no_consecutive_validation_leak(self):
        n = 13
        y = np.arange(13 * 2)
        x = {k: y[:, None] for k in of.NAMES}

        def mock_fit(x, train):
            top = train[-1]

            def predict(rows):
                self.assertEqual(rows[0, 0], top + 3)
                return np.full((len(rows), 2), 0.5)

            return SimpleNamespace(predict_proba=predict)

        with patch.object(of, "fit", mock_fit):
            self.assertEqual(of.cross_validate(x, y, n)["selected"], "rate")

    def test_no_cherry_picking(self):
        loss = {k: [0.2] * 9 for k in of.NAMES}
        loss["batch"] = [0.01] * 4 + [0.21] * 5
        self.assertEqual(of.choose(loss), "rate")
        loss["spans"] = [0.19] * 5 + [0.20] * 4
        self.assertEqual(of.choose(loss), "spans")

    def test_study_checks_and_controlled_ablation(self):
        r = json.loads((F / "results.json").read_bytes())
        self.assertEqual(r["source"]["plan"], sha(F / "PROTOCOL.md"))
        self.assertEqual(r["source"]["engine"], sha(ac.__file__))
        self.assertFalse(r["results"]["0"]["advance"])
        self.assertEqual(r["test"], 13 * 719)
        x = json.loads((F / "transfer.json").read_bytes())
        for s in x.values():
            k = of.choose(s["selection"]["loss"])
            self.assertEqual(k, s["selection"]["selected"])
            for d in s["results"]["main"].values():
                rows = d["models"]
                self.assertAlmostEqual(
                    d["gain"], rows["rate"]["brier"] - rows[k]["brier"]
                )
                for model in rows.values():
                    self.assertAlmostEqual(model["brier"], np.mean(model["loss"]))
        for ms in ["0", "30000"]:
            for k, ctl in [("batch", "batch_tree"), ("rate", "rate_tree")]:
                self.assertAlmostEqual(
                    x["launch"]["results"]["main"][ms]["models"][k]["brier"],
                    r["results"][ms]["overall"]["models"][ctl]["brier"],
                )

    def test_require_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv = root / "x.csv"
            csv.write_text("receipt_ms\n1\n")
            cfg = root / "card.json"
            cfg.write_text(
                json.dumps(
                    dict(
                        start_ms=3600001,
                        covered_from_ms=0,
                        covered_through_ms=3600001,
                        unit="hour",
                        fit_blocks=12,
                        test_blocks=2,
                        capacity=100,
                    )
                )
            )
            with self.assertRaisesRegex(ValueError, "coverage"):
                of.main(
                    SimpleNamespace(csv=csv, config=cfg, lock=root / "lock", audit=None)
                )
