"""Small checks that run offline, without raw archives or the R data reader."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from benchmarks.system.auto.blind_series import audit, follow
from ml_system.auto import angle_trial as trial, frontier, seal


class ArchiveForecast(unittest.TestCase):
    def test_scale_and_boundaries(self):
        for arm in trial.ARMS[1:]:
            for n in (2, 8, 24):
                for v in (0.0, 4.0):
                    np.testing.assert_allclose(trial.path(np.full(n, v), 4, 8, arm), v)
        x = np.tile([5.0, 10.0, 20.0, 15.0], 16)
        np.testing.assert_allclose(trial.factors(x, 4), x / x.mean())
        np.testing.assert_allclose(trial.path(x, 4, 8, "lag"), x[:8])
        x[0] = 0
        np.testing.assert_allclose(trial.factors(x, 4), 1)

    def test_delay_depends_on_gain_and_prefix(self):
        x = np.arange(6.0) * 2
        # The best one-step gain on a rising line is one, with zero delay.
        np.testing.assert_allclose(trial.path(x, 1, 3, "lag"), [11, 12, 13])
        a = 0.55
        delay = sum((1 - a) ** j for j in range(1, len(x)))
        level = x[0]
        for y in x[1:]:
            level += a * (y - level)
        np.testing.assert_allclose(
            trial.path(x, 1, 3, "fixed_gain"), level + np.arange(1, 4) + delay
        )

    def test_different_horizons_and_zero(self):
        x = np.array([[0.0, 1.0, np.nan], [1.0, 1.0, 1.0]])
        pred = np.array([[0.0, 3.0, np.nan], [1.0, 1.0, 0.0]])
        np.testing.assert_allclose(
            audit.measure(pred, x, np.isfinite(x)), [50.0, 200 / 3]
        )
        pred[0, 0] = np.nan
        with self.assertRaises(ValueError):
            audit.measure(pred, x, np.isfinite(x))

    def test_no_double_count_or_masking_major_loss(self):
        def wins(c, h, q, y):
            return follow.decision(
                dict(cif_2016=c, hospital=h, tourism_quarterly=q, tourism_yearly=y)
            )["passes"]

        self.assertFalse(wins(0, 0, 1, 1))
        self.assertFalse(wins(2, 2, -0.11, -0.11))
        self.assertFalse(wins(0.01, 0.01, -0.1, -0.1))
        self.assertTrue(wins(0, 0.1, 0.2, -0.1))

    def test_seal_before_inference(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            raw = root / "input"
            digest = seal.save(
                raw,
                [dict(id="a", group="g", period=1, horizon=2, values=list(range(10)))],
            )
            trial.run(raw, root / "out", digest, "lag")
            raw.write_text("[]")
            with self.assertRaises(ValueError):
                trial.run(raw, root / "another", digest, "lag")
            self.assertFalse((root / "another").exists())

    def test_evidence(self):
        def doc(name):
            return json.loads((audit.HERE / name).read_bytes())

        initial = doc("audit.json")
        self.assertEqual(initial["receipt"], doc("freeze.json")["receipt"])
        self.assertTrue(all(initial["earlier_recalculation"].values()))
        self.assertEqual(
            initial["top"],
            sorted(initial["methods"], key=lambda k: initial["methods"][k]["series"])[
                :10
            ],
        )
        d = doc("transfer.json")
        lock = doc("transfer-lock.json")
        self.assertEqual(d["receipt"], seal.sha(audit.HERE / "transfer-lock.json"))
        self.assertEqual(lock["files"], follow.source())
        for key, row in dict(m3=d["after_reveal"], **d["transfer"]).items():
            self.assertEqual(lock["paths"][key]["costs"], row["costs"])
            self.assertEqual(set(row["costs"]), set(trial.ARMS))
        for arm, result in d["decisions"].items():
            self.assertEqual(
                result,
                follow.decision(
                    {
                        k: v["scores"][arm]["gain"]["mean"]
                        for k, v in d["transfer"].items()
                    }
                ),
            )
        self.assertTrue(
            any(
                row.get("sha256") == seal.sha(audit.HERE / "transfer.json")
                for row in frontier.local_trials("seasonality demand")
            )
        )
