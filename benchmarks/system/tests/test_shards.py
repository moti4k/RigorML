"""Bounded file processing, arrival audits and causality of derived features."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from examples.research import arrival_scan, quote_parts
from ml_system.auto.shards import map_files


class Shards(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "parts"
        self.data = {k: self.root / k for k in ("b", "a")}
        for k, f in self.data.items():
            f.write_text(k)

    def visit(self, transform, version=1):
        return list(map_files(self.data, self.cache, transform, recipe={"v": version}))

    @staticmethod
    def write(src, dst):
        dst.write_text(src.read_text().upper())
        return {"rows": 1}

    def test_partial_run_and_invalidation(self):
        def stop(src, dst):
            stats = self.write(src, dst)
            if src.name == "b":
                raise RuntimeError("interrupt")
            return stats

        with self.assertRaises(RuntimeError):
            self.visit(stop)
        self.assertEqual(len(list(self.cache.iterdir())), 1)
        p = self.visit(self.write)
        self.assertEqual(
            [(i.key, i.reused, i.file.read_text()) for i in p],
            [("a", True, "A"), ("b", False, "B")],
        )
        self.data["b"].write_text("different")
        self.assertEqual([i.reused for i in self.visit(self.write)], [True, False])
        self.assertEqual([i.reused for i in self.visit(self.write, 2)], [False, False])
        p[0].file.write_text("changed")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.visit(self.write)

    def test_moving_inputs_and_reserve(self):
        def move(src, dst):
            src.write_text("changed")
            return self.write(src, dst)

        with self.assertRaisesRegex(ValueError, "changed"):
            self.visit(move)
        with self.assertRaisesRegex(OSError, "reserve"):
            list(
                map_files(
                    self.data,
                    self.cache,
                    self.write,
                    recipe={"v": 1},
                    reserve_bytes=10**30,
                )
            )
        self.data["b"] = self.data["a"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.visit(self.write)

    def test_delays_and_copies(self):
        clock = pa.timestamp("ms", tz="UTC")
        p = self.root / "file.parquet"
        pq.write_table(
            pa.table(
                {
                    "timestamp": pa.array([0] * 8, type=clock),
                    "timestamp_received": pa.array(
                        [-1, 0, 500, 501, 1001, 5001, 300001, None], type=clock
                    ),
                    "event_type": [
                        "book",
                        "book",
                        None,
                        "change",
                        "change",
                        "change",
                        "change",
                        "book",
                    ],
                }
            ),
            p,
            row_group_size=2,
        )
        q = self.cache / p.name
        q.parent.mkdir()
        q.write_bytes(p.read_bytes())
        (row,) = arrival_scan.audit([p, q], self.cache)
        self.assertEqual(row["all"], dict(zip(arrival_scan.BANDS, [1, 2, 1, 1, 1, 1])))
        self.assertEqual(row["missing_clocks"], 1)
        self.assertEqual(sum(row["book"].values()), 2)
        q.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "Different content"):
            arrival_scan.unique([p, q])

    def test_wrong_units(self):
        p = self.root / "clock.parquet"
        pq.write_table(pa.table({"timestamp": [1]}), p)
        with self.assertRaisesRegex(ValueError, "UTC timestamp"):
            list(arrival_scan.audit([p], self.cache))

    def test_prefix_conflicts_and_missing_books(self):
        def records(ms):
            return pd.DataFrame(
                dict(start=0, ts=ms, asset="id", a=0.6, b=0.4, az=5, bs=6, ad=10, bd=12)
            )

        x = records([9000, 9500, 9500, 10001, 10500, 10500, 15500, 19999, 20001])
        x.loc[5, "bs"] = 8
        x.loc[7, "a"] = 0.35
        full, stats = quote_parts.panel(x)
        prefix, _ = quote_parts.panel(x.iloc[:3])
        self.assertEqual(stats["conflicting_ms"], 1)
        self.assertEqual(stats["unique_rows"], len(x) - 1)
        pd.testing.assert_series_equal(
            full.filter(regex="^(obs|lag)_").iloc[0],
            prefix.filter(regex="^(obs|lag)_").iloc[0],
        )
        self.assertEqual(full.obs_age[0], 500)
        self.assertTrue(pd.isna(full.in_a[0]))
        self.assertTrue(pd.isna(full.obs_a[1]))
        self.assertEqual(full.out_a[0], 0.6)
        self.assertTrue(pd.isna(full.obs_a[2]))
        x.loc[0, "asset"] = "other"
        with self.assertRaisesRegex(ValueError, "one asset"):
            quote_parts.panel(x)

    def test_boundary_and_resume(self):
        x = pd.DataFrame(
            dict(
                ts=[299999, 310001],
                start=[0, 300],
                asset=["A", "B"],
                a=0.6,
                b=0.4,
                az=5,
                bs=6,
                ad=10,
                bd=12,
            )
        )
        p = self.root / "19700101.parquet"
        x.to_parquet(p)
        (item,) = map_files(
            {"day": p}, self.cache, quote_parts.reduce_day, recipe={"v": 1}
        )
        frame = pd.read_parquet(item.file)
        self.assertEqual(len(frame), 58)
        self.assertTrue(frame.obs_a.isna().all())
        self.assertEqual(frame.in_a[29], 0.6)
        x.loc[0, "ts"] = 300000
        with self.assertRaisesRegex(ValueError, "belong"):
            quote_parts.panel(x)
