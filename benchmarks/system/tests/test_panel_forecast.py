from pathlib import Path
import tempfile
import unittest
import numpy as np
from ml_system.auto import panel_forecast as p, seal


def series(uid="a", values=None):
    if values is None:
        values = np.arange(1.0, 26.0)
    return dict(id=uid, group="demo", period=4, horizon=3, values=list(values))


class Panel(unittest.TestCase):
    def test_endpoints(self):
        for n in (2, 5, 12, 20):
            for m in (1, 3, 4, 12):
                x = np.full(n, 4.0)
                out = p.candidates(x, m, 7)
                np.testing.assert_allclose(out, 4.0)
                self.assertEqual(out.shape, (7, len(p.NAMES)))
        np.testing.assert_allclose(p.errors([0, 5, 1], [0, 0, 3]), [0, 200, 100])

    def test_blind_validation(self):
        a, b = series(), series("b", np.arange(30, 0, -1))
        prior = p.solve([a, b])
        a["values"][-3:] = [120.0, 50.0, 430.0]
        later = p.solve([a, b])
        self.assertEqual(
            prior["decisions"]["demo"]["early"], later["decisions"]["demo"]["early"]
        )
        self.assertNotEqual(
            prior["decisions"]["demo"]["check"], later["decisions"]["demo"]["check"]
        )
        for key in ("early", "final"):
            self.assertAlmostEqual(sum(later["decisions"]["demo"][key]), 1, places=10)

    def test_origin_boundary(self):
        seen = []

        def native(x, m, h):
            seen.append((len(x), x[-1]))
            x[:] = 0
            return np.zeros(h)

        r = p.solve([series()], {"zero": native})
        self.assertEqual(seen, [(k, k) for k in (25, 22, 19, 16, 13)])
        self.assertEqual(r["forecasts"]["a"]["last"], [25.0] * 3)
        self.assertEqual(r["forecasts"]["a"]["repeat"], [22.0, 23.0, 24.0])
        self.assertEqual(
            p.solve([series(values=[1.0, 2.0])])["decisions"]["demo"]["selected"],
            "fixed",
        )

    def test_failures(self):
        for rows in (
            [series(), series()],
            [dict(series(), future=[1])],
            [series(values=[1, -1])],
            [series(values=[0.0, np.inf])],
        ):
            with self.assertRaises(ValueError):
                p.solve(rows)
        with self.assertRaises(ValueError):
            p.solve([series()], {"bad": lambda x, m, h: [1.0]})
        with self.assertRaises(ValueError):
            p.solve([series()], {"last": lambda x, m, h: [1.0] * h})

    def test_receipt(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "panel.json"
            out = Path(t) / "result.json"
            digest = seal.save(f, [series()])
            receipt = p.freeze(f, out, digest)["receipt"]
            self.assertEqual(seal.load(out, receipt)["history"], digest)
            with self.assertRaises(FileExistsError):
                p.freeze(f, out, digest)
            f.write_bytes(f.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                p.freeze(f, out, digest)
