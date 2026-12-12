from importlib.util import find_spec
import tempfile
from pathlib import Path
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch") and find_spec("PIL"), "Install the vision environment")
class DocumentTests(unittest.TestCase):
    def test_overlap(self):
        from benchmarks.campaign import documents_trial as d
        rng = np.random.default_rng(42)
        pages = [rng.random((3, 32, 32), dtype=np.float32) for _ in range(10)]*2
        g = np.array([d.template(page[2]) for page in pages])
        left, right = d.split(g, 41)
        self.assertEqual(d.nearest(pages, g, left, right)["same_template"], 0)
        self.assertEqual(d.nearest(pages, g, range(10), range(10, 20))["same_template"], 10)

    def test_channel_shape_and_reload(self):
        from ml_system import document_regression as m
        x = m.inputs(np.random.default_rng(81).random((42, 43), dtype=np.float32))
        self.assertEqual(m.local_control(x).shape, (42, 43))
        self.assertTrue(np.allclose(m.local_control(m.inputs(np.full((32, 36), .7))), 1))
        pages = [np.concatenate((x, x[:1]))]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"model.npz"
            model = m.train(pages, 42, False, 2)
            result = m.predict(model, x)
            self.assertTrue(np.isfinite(result).all())
            self.assertEqual(result.shape, (42, 43))
            x[1] = 0
            np.testing.assert_array_equal(result, m.predict(model, x))
            m.save(model, path)
            np.testing.assert_array_equal(result, m.predict(m.load(path, False), x))
            with self.assertRaises(ValueError):
                m.inputs(np.array([[np.inf]]))
