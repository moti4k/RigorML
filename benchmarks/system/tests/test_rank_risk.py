import json
from datetime import date
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
import io
import argparse

import numpy as np
from ml_system.auto import rank_risk as risk, seal
from benchmarks.system.auto.m6 import study


class RankRisk(unittest.TestCase):
    def test_exact_ties_capacity_and_direction(self):
        y = risk.observed([2, 0, 1, 1, 1, 3], 3)
        np.testing.assert_array_equal(y[[0, 1, 5]], [[0, 0, 1], [1, 0, 0], [0, 0, 1]])
        np.testing.assert_allclose(y[2:5], [[1 / 3, 2 / 3, 0]] * 3)
        self.assertEqual(risk.rps(y, y), 0)
        self.assertAlmostEqual(risk.rps([[1, 0, 0]], [[0, 0, 1]]), 2 / 3)
        uniform = np.full((100, 5), 0.2)
        self.assertAlmostEqual(risk.rps(uniform, risk.observed(np.arange(100))), 0.16)
        with self.assertRaises(ValueError):
            risk.rps([[0.8, 0.1]], [[0, 1]])

    def test_brute_simulation(self):
        draws = np.random.default_rng(42).integers(0, 8, (35, 10))
        both = np.vstack([draws, -draws])
        truth = np.mean([risk.observed(x) for x in both], 0)
        np.testing.assert_allclose(risk.simulation(draws, 5), truth)
        for data in (np.ones((3, 10)), draws):
            for p in risk.forecast(data, pairs=50).values():
                np.testing.assert_allclose(p.sum(0), 2)
                np.testing.assert_allclose(p.sum(1), 1)
                np.testing.assert_allclose(p, p[:, ::-1])
        for x in (draws[:, :6], [[np.nan] * 10] * 3, draws[:1]):
            with self.assertRaises(ValueError):
                risk.forecast(x)

    def test_common_scale_and_location(self):
        x = np.random.default_rng(9).normal(size=(30, 10))
        p = risk.forecast(x, pairs=90)
        z = risk.forecast(7 * x, pairs=90)
        shifted = risk.forecast(x - x.mean(1, keepdims=True), pairs=90)
        for key in p:
            np.testing.assert_array_equal(p[key], z[key])
        np.testing.assert_array_equal(p["joint"], shifted["joint"])
        self.assertFalse(np.array_equal(p["independent"], shifted["independent"]))

    def test_cli_prefix_and_order(self):
        header = "date,item,value\n"
        rows = [
            f"2022-01-0{i},{name},{k + i * i}\n"
            for i in range(1, 5)
            for k, name in enumerate("EDCBA")
        ]
        cli = argparse.ArgumentParser()
        risk.bind(cli.add_subparsers())
        with tempfile.TemporaryDirectory() as root:
            data = Path(root) / "input.csv"
            checks = []
            for j, text in enumerate(
                ["".join(rows), "".join(rows[::-1]) + "2022-01-05,E,-8\n"]
            ):
                data.write_text(header + text)
                dst = Path(root) / f"{j}.json"
                args = cli.parse_args(
                    [
                        "rank-risk",
                        str(data),
                        str(dst),
                        "--as-of",
                        "2022-01-04",
                        "--relative",
                    ]
                )
                with redirect_stdout(io.StringIO()) as out:
                    risk.main(args)
                obj = seal.load(dst, json.loads(out.getvalue())["receipt"])
                self.assertEqual(obj["items"], list("ABCDE"))
                self.assertIn("relative_independent", obj["probabilities"])
                checks.append(obj["probabilities"])
                with self.assertRaises(FileExistsError):
                    risk.main(args)
            self.assertEqual(*checks)
            for table in (rows[:-1], rows + rows[:1], rows[10:], rows[:-5]):
                with self.assertRaises(ValueError):
                    risk.snapshot(
                        (header + "".join(table)).encode(),
                        date(2022, 1, 4),
                        2 if table == rows[:-5] else 60,
                    )

    def test_study_protocol(self):
        rows = [dict(uniform=0.16, half_joint=0.15)] * 12
        self.assertTrue(study.contrast(rows, "uniform")["consistent"])
        changed = rows[:6] + [dict(uniform=0.16, half_joint=0.17)] * 6
        self.assertFalse(study.contrast(changed, "uniform")["consistent"])
        with self.assertRaises(ValueError):
            study.contrast(rows[:-1], "uniform")
        forecasts = {k: [[1, 0, 0, 0, 0]] * 5 for k in study.RULES}
        with self.assertRaises(ValueError):
            study.grade(forecasts, risk.observed(range(5)))
