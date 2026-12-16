"""Compare the partitioned join with a dense clock oracle."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from ml_system.auto.asof import latest


class ClockJoin(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def inputs(self, df):
        out = []
        for i in range(3):
            p = self.root / f"{i}.parquet"
            df.iloc[i::3].to_parquet(p, index=False)
            out.append(p)
        return out

    def test_scrambled_clocks_versus_dense(self):
        rng = np.random.default_rng(108)
        x = pd.DataFrame(
            dict(
                t=rng.integers(10, 9000, 23043),
                a=rng.normal(size=23043),
                b=rng.integers(1, 99, 23043),
            )
        )
        times = np.r_[np.arange(0, 9023, 13), 5, 5, 719, 9022]
        paths = self.inputs(x)
        ref = x.groupby("t")[["a", "b"]].mean().reset_index()
        targets = pd.DataFrame({"cutoff": np.unique(times)})
        for mode in ["mean", "reject"]:
            if mode == "reject":
                ref["bad"] = ref.t.isin(x.t[x.t.duplicated()])
            expected = pd.merge_asof(
                targets, ref, left_on="cutoff", right_on="t"
            ).set_index("cutoff")
            if mode == "reject":
                expected.loc[expected.pop("bad").eq(True), :] = np.nan
            for bs in [73, 65536]:
                result = latest(
                    paths[::-1],
                    times[::-1],
                    clock="t",
                    values=["a", "b"],
                    ties=mode,
                    batch_size=bs,
                )
                np.testing.assert_array_equal(result.index, expected.index)
                for name in ["t", "a", "b"]:
                    np.testing.assert_allclose(
                        result[name].to_numpy(dtype=float, na_value=np.nan),
                        expected[name],
                        atol=1e-14,
                    )

    def test_tie_does_not_restore_stale_measurement(self):
        x = pd.DataFrame(dict(t=[10, 4, 10, 26], a=[1, 2, 3, 6]))
        got = latest(
            self.inputs(x), [3, 4, 10, 20, 26], clock="t", values=["a"], ties="reject"
        )
        np.testing.assert_allclose(got.a, [np.nan, 2, np.nan, np.nan, 6])

    def test_clocks_are_exact_and_missing_values_fail(self):
        t = 2**55
        x = pd.DataFrame(dict(t=[t + 1, t, t + 2], a=[4, 5, 6]))
        got = latest(
            self.inputs(x), [t - 1, t, t + 1], clock="t", values=["a"], ties="mean"
        )
        self.assertEqual(got.t.loc[t + 1], t + 1)
        self.assertTrue(pd.isna(got.t.loc[t - 1]))
        for bad in [x.assign(a=np.nan), x.assign(t=1.5), x.assign(t=-1)]:
            with self.assertRaises(ValueError):
                latest(self.inputs(bad), [4], clock="t", values=["a"], ties="mean")
