from pathlib import Path
import tempfile
import unittest
import json
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.system.auto.contrasts import study, peers
from ml_system import trading


class Cases(unittest.TestCase):
    def test_receipts(self):
        records, key = trading.library()
        cards = [r for r in records if "contrast" in r]
        matched = trading.contrast_results(cards, key)
        self.assertEqual(len(matched), 15)
        self.assertTrue(all(not r["verified_profit"] for r in matched.values()))
        self.assertEqual(
            sum(r["performance_ceiling"] == "E2" for r in matched.values()), 11
        )
        self.assertFalse(trading.contrast_results(cards, "bad"))
        with tempfile.TemporaryDirectory() as t:
            for file in ("index.json", "results.json", "peers.json"):
                (Path(t) / file).write_bytes((study.HERE / file).read_bytes())
            with (Path(t) / "peers.json").open("a") as f:
                f.write(" ")
            self.assertFalse(trading.contrast_results(cards, key, Path(t)))

    def test_state_boundary(self):
        x = np.random.default_rng(59).normal(size=(72, 10))
        z = study.state(x)
        alt = x.copy()
        alt[:24] += 100
        np.testing.assert_array_equal(z[24:], study.state(alt)[24:])
        np.testing.assert_allclose(z[47, :, 0], x[24:48].mean(axis=0))
        np.testing.assert_array_equal(z[:48], study.state(x[:48]))
        self.assertAlmostEqual(
            study.duration(np.array([1, 4, 8]), np.array([0.3, 0.5, 0.9])),
            (0.3 * 3 + 0.5 * 4) / 7,
        )

    def test_future_and_held_entities(self):
        x = np.random.default_rng(67).normal(size=(720, 10, 2))
        y = (x[:-3, :, 0] > 0).astype(int)
        with threadpool_limits(limits=1):
            p = study.forecast(x, y, 8)
            y[:, 8:] = 1 - y[:, 8:]
            y[357:] = 1 - y[357:]
            self.assertEqual(p.shape, (357, 2))
            np.testing.assert_array_equal(p, study.forecast(x, y, 8))
            z = x.copy()
            z[630:] += 100
            np.testing.assert_array_equal(p[:270], study.forecast(z, y, 8)[:270])

    def test_recalculate_subsets(self):
        doc = json.loads((study.HERE / "peers.json").read_bytes())
        for batch in ("June", "September"):
            rows = doc[batch]["rows"]
            for row in rows.values():
                self.assertEqual(len(row["subset_briers"]), 120)
                self.assertAlmostEqual(np.mean(row["subset_briers"]), row["average"])
                self.assertEqual(
                    row["subsets_better"],
                    sum(v < row["full"] for v in row["subset_briers"]),
                )
                self.assertAlmostEqual(row["full"], row["others"])
            self.assertEqual(peers.summary(rows)["revisit"], batch == "September")

    def test_prior_results(self):
        doc = json.loads((study.HERE / "results.json").read_bytes())
        self.assertEqual(study.paired(doc["months"]), doc["paired"])
        self.assertEqual(study.cases(), doc["constructed"])
        self.assertFalse(doc["execution"]["changed_duration"])
        self.assertEqual(sum(doc["locations"].values()), 44)
        self.assertTrue(
            all(
                m["future_changes"] == dict(fit=0, invalid=3570)
                for m in doc["months"].values()
            )
        )
