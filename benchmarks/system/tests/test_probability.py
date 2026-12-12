"""Boundaries, exported predictions and fit counts for probability classification."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import softmax

from ml_system import classify as c, probability as p


class CalibrationTests(unittest.TestCase):
    def test_loss_identity_and_bounds(self):
        y = np.array([0, 1, 0, 0])
        proba = np.array([[.75, .25]] * 4)
        scores = np.log(proba)
        self.assertAlmostEqual(p.scale(scores, y), 1.0, places=5)
        self.assertAlmostEqual(p.scale(scores / 2, y), 2.0, places=4)
        self.assertAlmostEqual(p.row_loss(proba, y).sum(), -3 * np.log(.75) - np.log(.25))
        self.assertEqual(p.scale(np.zeros_like(scores), y), 1.0)
        self.assertTrue(np.isfinite(p.row_loss(softmax(1e4 * scores, axis=1), y)).all())
        with self.assertRaises(ValueError):
            p.scale(scores, np.array([0, -1, 1, 1]))
        with self.assertRaises(ValueError):
            p.scale(np.full_like(scores, np.nan), y)

    def test_selection_labels_cannot_change_scaler(self):
        scores = np.array([[0, -1], [1, 0], [1, 0], [0, -1]] * 2)
        y = np.array([0, 1, 0, 0])
        packet = dict(linear=scores, partner=scores * 10)
        a = p.decide(packet, y, y)
        b = p.decide(packet, y, 1-y)
        self.assertEqual(a["inverse_temperature"], b["inverse_temperature"])
        self.assertNotEqual(a["selection_loss"], b["selection_loss"])
        self.assertEqual(p.decide(dict.fromkeys(p.MODELS, scores*0), y, y)["selected"], "linear")
        for key in p.MODELS:
            after = p.variants(packet, a["inverse_temperature"])
            np.testing.assert_array_equal(np.argmax(after[key], axis=1),
                                          np.argmax(after["scaled-"+key], axis=1))

    def test_class_and_group_support(self):
        with self.assertRaises(ValueError):
            c.validate(dict(id="id", target="y", text="y", max_fits=10, seeds=[4]))
        with self.assertRaises(ValueError):
            c.validate(dict(id="id", target="y", text="text", max_fits=4, seeds=[4, 5]))
        y = np.repeat(np.arange(3), 50)
        group = np.repeat(np.arange(75), 2)
        parts = p.partition(y, group, 80)
        for i, a in enumerate(parts):
            self.assertFalse(set(group[a]) & set(group[parts[i-1]]))
        frame = pd.DataFrame(dict(text=["Hello   World", " HELLO world "], group=["first", "second"]))
        with self.assertRaises(ValueError):
            c.groups_for(frame, dict(text="text", group="group"), None)


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.train, self.test = self.base / "train.csv", self.base / "test.csv"
        self.root = self.base / "run"
        self.spec = dict(id="id", target="label", seeds=[41, 42], max_fits=6, numeric=["x", "z"])
        rng = np.random.default_rng(7)
        k = np.arange(120)
        self.data = pd.DataFrame(dict(id=k, label=k % 3, x=k % 3 + rng.normal(size=len(k)),
                                      z=rng.normal(size=len(k))))
        self.data.to_csv(self.train, index=False)
        self.new = self.data.iloc[:10].drop(columns="label").assign(id=[f"0{i}" for i in range(10)])
        self.new.to_csv(self.test, index=False)

    def test_unshared_predictions_match_and_resume_chk(self):
        plan = c.fit(self.root, self.spec, self.train)
        self.assertEqual(plan["budget"]["attempts"], 6)
        with patch.object(p, "estimator", side_effect=AssertionError):
            self.assertEqual(plan, c.fit(self.root, self.spec, self.train))
        ref = c.fit(self.base / "split", dict(self.spec, max_fits=8), self.train, shared=False)
        self.assertEqual(ref["budget"]["attempts"], 8)
        _, ids, columns, saved = c.predict_all(self.root, self.test)
        self.assertEqual(ids.iloc[0], "00")
        self.assertEqual(columns, ["0", "1", "2"])
        expected = c.predict_all(self.base / "split", self.test)[-1]
        for seed in expected:
            for name, values in saved[seed].items():
                np.testing.assert_array_equal(values, expected[seed][name])
                np.testing.assert_allclose(values.sum(axis=1), 1)
        self.new.assign(label=1).to_csv(self.test, index=False)
        with self.assertRaises(ValueError):
            c.predict_all(self.root, self.test)
        self.data.iloc[:10].drop(columns="label").to_csv(self.test, index=False)
        with self.assertRaisesRegex(ValueError, "overlap"):
            c.predict_all(self.root, self.test)

    def test_changed_input_or_corrupt_model_rejected(self):
        plan = c.fit(self.root, self.spec, self.train)
        self.data.assign(x=0).to_csv(self.train, index=False)
        with self.assertRaisesRegex(ValueError, "Frozen record"):
            c.fit(self.root, self.spec, self.train)
        (self.root / "fits" / plan["models"]["shared"]["linear"]).write_bytes(b"bad")
        with patch.object(c.joblib, "load", side_effect=AssertionError), self.assertRaisesRegex(
                ValueError, "Changed fit artifact"):
            c.predict_all(self.root, self.test)

    def test_text_classifier_and_grouping(self):
        spec = dict(id="id", target="label", seeds=[8], max_fits=4, text="word")
        values = [f"word {i} " + ("rock", "paper", "stone")[i % 3] for i in range(len(self.data))]
        self.data.assign(word=values).to_csv(self.train, index=False)
        self.new.assign(word="rock three").to_csv(self.test, index=False)
        c.fit(self.root, spec, self.train)
        choice = c.predict_all(self.root, self.test)[-1]["8"]["selected"]
        self.assertTrue(np.isfinite(choice).all())
        self.assertEqual(choice.shape, (10, 3))
