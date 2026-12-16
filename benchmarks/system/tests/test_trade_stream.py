"""Streaming parity, separate sessions, and fail-closed archive checks."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from benchmarks.system.auto import prints
from ml_system.auto import join, trades, trade_stream
from ml_system.auto.seal import load, save, sha


def books():
    return pd.DataFrame(
        dict(
            session=[1] * 5 + [2] * 3,
            segment=[1, 1, 1, 2, 2, 1, 1, 1],
            ms=np.arange(100, 900, 100),
            bid=99.0,
            ask=101.0,
            bid_size=2.0,
            ask_size=6.0,
        )
    )


def tape(t):
    return pd.DataFrame(
        dict(
            transact_time=t,
            agg_trade_id=np.arange(len(t)),
            is_buyer_maker=np.arange(len(t)) % 3 == 0,
            quantity=np.arange(len(t)) * 0.13 + 0.2,
        )
    )


class TradeStream(unittest.TestCase):
    cfg = dict(lag_ms=50, start_ms=0, stop_ms=1000)

    def test_equal_clocks_across_batches(self):
        for seed in range(10):
            times = np.sort(np.random.default_rng(seed).integers(0, 20, 200)) * 50
            raw = tape(times)
            want = trades.incremental(books(), raw, **self.cfg)
            for batch in (1, 7, 101, 200):
                parts = (raw.iloc[i : i + batch] for i in range(0, len(raw), batch))
                actual = trade_stream.align(
                    [books().iloc[:5].copy(), books().iloc[5:].copy()],
                    parts,
                    **self.cfg,
                )
                np.testing.assert_array_equal(
                    pd.concat(list(actual)).signed_volume, want
                )

    def test_before_and_after_tape(self):
        for times in ([1, 5], [800, 900], [150, 150, 150], [500, 699, 750]):
            raw = tape(times)
            actual = list(trade_stream.align([books()], [raw], **self.cfg))[0]
            np.testing.assert_array_equal(
                actual.signed_volume, trades.incremental(books(), raw, **self.cfg)
            )

    def test_tail_checks_before_publication(self):
        for key, value in (
            ("agg_trade_id", 9),
            ("transact_time", 800),
            ("quantity", -1),
            ("transact_time", 1000),
        ):
            with (
                self.subTest(key=key, value=value),
                tempfile.TemporaryDirectory() as name,
            ):
                root = Path(name)
                b, path, out = (
                    root / s for s in ("book.csv", "tape.csv", "out.parquet")
                )
                books().to_csv(b, index=False)
                raw = tape([120, 650, 850, 880, 910])
                raw.loc[4, key] = value
                raw.to_csv(path, index=False)
                with (
                    patch.object(trade_stream, "BATCH", 2),
                    self.assertRaises(ValueError),
                ):
                    join.join(b, path, out, **self.cfg)
                self.assertFalse(out.exists())
                self.assertFalse(out.with_suffix(".parquet.join.json").exists())

    def test_pinned_sessions(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            b = root / "depth.parquet"
            books().to_parquet(b, index=False, row_group_size=2)
            records, expected = [], []
            for i, times in enumerate(([100, 150, 250, 450], [550, 690, 700])):
                raw = tape(times)
                p = root / ("first.csv.zip" if not i else "second.parquet")
                if i:
                    raw.to_parquet(p, index=False)
                else:
                    raw.to_csv(p, compression="zip", index=False)
                opts = dict(start_ms=i * 500, stop_ms=(i + 1) * 500)
                records.append(
                    dict(session=str(i + 1), file=p.name, sha256=sha(p), **opts)
                )
                book = books().loc[lambda z: z.session == i + 1]
                expected.extend(trades.incremental(book, raw, lag_ms=50, **opts))
            meta, out = root / "parts.json", root / "result.parquet"
            digest = save(meta, records)
            with patch.object(trade_stream, "BATCH", 1):
                ticket = join.join(b, meta, out, lag_ms=50, manifest_sha256=digest)
            receipt = load(out.with_suffix(".parquet.join.json"), ticket)
            self.assertEqual(receipt["tape_rows"], 7)
            self.assertEqual([x["tape_rows"] for x in receipt["sessions"]], [4, 3])
            np.testing.assert_allclose(
                pd.read_parquet(out).signed_volume, expected, atol=1e-14
            )
            for i, bad in enumerate(
                (
                    records[::-1],
                    records[:1],
                    records * 2,
                    [records[0], dict(records[1], start_ms=450)],
                    [records[0], dict(records[1], file="../other")],
                    [records[0], dict(records[1], sha256="wrong")],
                )
            ):
                digest = save(root / str(i), bad)
                self.assertRaises(
                    ValueError,
                    join.join,
                    b,
                    root / str(i),
                    root / "bad.parquet",
                    lag_ms=50,
                    manifest_sha256=digest,
                )
                self.assertFalse((root / "bad.parquet").exists())
            self.assertRaises(
                ValueError,
                join.join,
                b,
                meta,
                root / "bad.parquet",
                lag_ms=50,
                manifest_sha256="changed",
            )

    def test_move_count_cannot_hide_a_changed_population(self):
        old = dict(
            training=[dict(labels=9, rows=11)],
            features=["queue"],
            forecasts=[dict(clocks="a")],
        )
        depth = dict(deepcopy(old), training=[dict(labels=9, rows=11, moves=5)])
        new = dict(deepcopy(depth), features=["queue", "traded"])
        prints.matched(old, depth, new)
        for key in ("moves", "labels", "rows"):
            bad = deepcopy(new)
            bad["training"][0][key] -= 1
            self.assertRaises(ValueError, prints.matched, old, depth, bad)
        depth["training"][0]["labels"] = 8
        self.assertRaises(ValueError, prints.matched, old, depth, new)
