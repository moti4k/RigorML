import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from examples.research import latency as study
from ml_system.auto.seal import sha


def fixture():
    data = pd.DataFrame(
        dict(
            start=[0, 0],
            offset=[10000, 20000],
            forecast=[0.125, -0.125],
            obs_age=0,
            lag_age=0,
        )
    )
    for k, move in (
        ("in", 0),
        ("out", 0.125),
        ("slow_in", 0.0625),
        ("slow_out", 0.125),
    ):
        mid = 0.5 + np.array([move, -move])
        for col, value in dict(b=mid - 0.01, a=mid + 0.01, bs=5, az=5, age=0).items():
            data[k + "_" + col] = value
    return data


class LatencyTest(unittest.TestCase):
    def test_exact_identity_and_directional_spread(self):
        r = study.daily(fixture(), 5)
        self.assertEqual(r["entry_loss"], r["total_loss"])
        self.assertEqual(r["exit_loss"], 0)
        self.assertEqual(r["slow_gain"], 0)
        self.assertAlmostEqual(r["fast_quoted_move"], 2 * (0.125 - 0.02))
        self.assertEqual(r["visible"], 2)
        x = fixture()
        x.loc[1, "slow_out_az"] = 4
        s = study.daily(x, 5)
        self.assertEqual(s["visible"], 1)
        self.assertEqual(r["slow_gain"], s["slow_gain"])

    def test_missing_and_stale_quotes(self):
        x = fixture()
        x.loc[1, "slow_in_age"] = 501
        a = study.daily(x, 5)
        self.assertEqual((a["fast"], a["slow"], a["common"]), (2, 1, 1))
        x.loc[0, "out_a"] = np.nan
        b = study.daily(x, 5)
        self.assertEqual(b["common"], 0)
        self.assertRaises(ValueError, study.summarize, {1: b})
        s = study.summarize({1: a, 2: b, 3: study.daily(fixture(), 5)})
        self.assertEqual(s["eligible"], 6)
        self.assertEqual(s["days_with_pairs"], 2)
        self.assertAlmostEqual(s["total_loss"], s["entry_loss"] + s["exit_loss"])
        self.assertAlmostEqual(
            s["fast_all_gain"] - s["slow_all_gain"],
            s["total_loss"] + s["coverage_difference"],
        )

    def test_frozen_calibration_and_temporal_boundary(self):
        day = study.daily(fixture(), 5)
        a = study.calibrate({1: day}, {2: day})
        self.assertEqual(a["slope"], 0.5)
        self.assertEqual(a["common"]["gain"], 0.0625**2)
        other = study.daily(fixture().assign(slow_out_a=0.9), 5)
        self.assertEqual(study.calibrate({1: day}, {2: other})["slope"], 0.5)
        self.assertRaises(ValueError, study.calibrate, {2: day}, {2: day})
        self.assertRaises(
            ValueError, study.calibrate, {1: dict(day, slow_xx=0)}, {2: day}
        )

    def test_forecast_coverage_is_checked_before_scoring(self):
        x = fixture()
        pred = x[study.KEYS + ["forecast"]]
        panel = x.drop(columns="forecast")
        self.assertEqual(len(study.align(panel, pred.iloc[::-1])), 2)
        for bad in (pred.iloc[:1], pred.assign(forecast=np.inf), pred.iloc[[1, 1]]):
            self.assertRaises(ValueError, study.align, panel, bad)

    def test_pinned_input_and_range(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = []
            frames = []
            for i, day in enumerate(["19700101", "19700102"]):
                frame = fixture().assign(start=i * 86400)
                frames.append(frame[study.KEYS + ["forecast"]])
                part = root / day
                frame.drop(columns="forecast").to_parquet(part)
                records.append(
                    json.dumps(
                        dict(
                            day=day,
                            file=day,
                            identity={"key": day},
                            output_sha256=sha(part),
                        )
                    )
                )
            manifest = root / "index"
            manifest.write_text("\n".join(records))
            path = root / "private"
            pd.concat(frames).to_parquet(path, index=False)
            args = (manifest, path, sha(path), "forecast", day, day, 5)
            self.assertEqual(
                study.run(*args, calibrate_from="19700101")["calibration"]["slope"], 0.5
            )
            self.assertRaises(ValueError, study.run, *args, calibrate_from=day)
            part.write_bytes(b"changed")
            self.assertRaisesRegex(ValueError, "Panel digest", study.run, *args)
            path.write_bytes(b"changed")
            self.assertRaisesRegex(ValueError, "forecast digest", study.run, *args)

    def test_forecast_in_calendar_gap(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = []
            for day in ("19700101", "19700103"):
                records.append(
                    json.dumps(
                        dict(
                            day=day,
                            file=day,
                            identity={"key": day},
                            output_sha256="unused",
                        )
                    )
                )
            manifest = root / "index"
            manifest.write_text("\n".join(records))
            path = root / "forecast"
            fixture().assign(start=86400).to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "Forecast date without panel"):
                study.run(
                    manifest, path, sha(path), "forecast", "19700101", "19700103", 5
                )
