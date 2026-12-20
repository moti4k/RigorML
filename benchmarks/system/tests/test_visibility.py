"""An out-of-order feed, a stale correction and a backfill need separate clocks."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ml_system.auto import visibility
from ml_system.auto.visibility import Stream
from benchmarks.system.auto.receipt.availability import evaluate


class Visibility(unittest.TestCase):
    def test_strict_boundaries_and_staleness(self):
        feed = Stream([5, 10, 15], [6, 9, 17], published=[7, 8, 20])
        self.assertEqual(feed.at([7, 8, 10, 11, 20, 21]).tolist(), [-1, 0, 0, 1, 1, 2])
        self.assertEqual(feed.at([20, 21, 22], max_age=6).tolist(), [-1, 2, -1])
        self.assertEqual(feed.at([18, 19, 20, 21], delay=0).tolist(), [1, 1, 1, 2])

    def test_older_event_and_late_superseded_revision(self):
        feed = Stream([8, 7, 8, 8], [9, 19, 12, 14], revision=[1, 7, 3, 2])
        self.assertEqual(feed.at([20, 10, 12, 13, 15]).tolist(), [2, 0, 0, 2, 2])

    def test_future_suffix_never_changes_decisions(self):
        short = Stream([4, 9], [6, 12], published=[5, 9])
        long = Stream(
            [4, 9, 7, 13, 9],
            [6, 12, 16, 13, 18],
            published=[5, 9, 7, 16, 10],
            revision=[1, 1, 1, 1, 2],
        )
        grid = np.arange(17)
        np.testing.assert_array_equal(short.at(grid), long.at(grid))
        self.assertEqual(long.at([17, 19]).tolist(), [3, 3])

    def test_false_available_and_missed_counts(self):
        feed = Stream([1, 3, 5], [2, 6, 7])
        stats, actual, proxy = feed.compare([2, 4, 5, 6, 7, 8], max_age=2, delay=0)
        self.assertEqual(actual.tolist(), [-1, -1, -1, -1, -1, -1])
        self.assertEqual(proxy.tolist(), [0, 1, 1, 2, 2, -1])
        self.assertEqual(stats["premature"], 5)
        self.assertEqual(stats["false_available"], 5)
        self.assertEqual(feed.compare([3], delay=4)[0]["missed"], 1)

    def test_random_permutations_against_exhaustive_search(self):
        rng = np.random.default_rng(1284)
        for _ in range(20):
            e, v = np.divmod(rng.choice(256, size=48, replace=False), 4)
            r = e + rng.integers(0, 27, len(e))
            p = e + rng.integers(0, 12, len(e))
            q = rng.integers(0, 90, 60)
            feed = Stream(e, r, published=p, revision=v)
            for d in (None, 0, 12):
                receipt = r if d is None else e + d
                for age in (None, 9):
                    expected = []
                    for t in q:
                        options = [
                            i
                            for i in range(len(e))
                            if max(e[i], p[i], receipt[i]) < t and (age is None or t - e[i] <= age)
                        ]
                        expected.append(max(options, key=lambda i: (e[i], v[i]), default=-1))
                    np.testing.assert_array_equal(feed.at(q, max_age=age, delay=d), expected)

    def test_int64_does_not_round_to_a_float(self):
        t = 1_800_000_000_000_000_000
        source = np.array([t, t + 1])
        feed = Stream(source, source)
        source[:] = 0
        self.assertEqual(feed.at([t, t + 1, t + 2]).tolist(), [-1, 0, 1])
        with self.assertRaises(ValueError):
            feed.at([t], delay=2**63 - 2)

    def test_reject_ambiguous_clocks(self):
        for event, receipt in (
            ([1], []),
            ([1], [1, 2]),
            ([1, 1], [2, 3]),
            ([-1], [0]),
            ([1.5], [2]),
            ([True], [1]),
            ([[1]], [1]),
        ):
            with self.assertRaises(ValueError):
                Stream(event, receipt)
        feed = Stream([1], [3])
        for bad in (-1, 0.1, True):
            with self.assertRaises(ValueError):
                feed.at([3], delay=bad)
            with self.assertRaises(ValueError):
                feed.at([3], max_age=bad)

    def test_files_do_not_mix_entities(self):
        with tempfile.TemporaryDirectory() as d:
            data, queries = Path(d) / "rows.csv", Path(d) / "q.csv"
            data.write_text("id,e,p,r,v\n01,1,1,2,1\n01,1,2,4,2\n")
            parser = argparse.ArgumentParser()
            visibility.bind(parser.add_subparsers())
            args = parser.parse_args(
                [
                    "visibility",
                    str(data),
                    str(queries),
                    "--event",
                    "e",
                    "--receipt",
                    "r",
                    "--decision",
                    "t",
                    "--key",
                    "id",
                    "--published",
                    "p",
                    "--revision",
                    "v",
                    "--delay",
                    "0",
                ]
            )
            queries.write_text("id,t\n1,3\n")
            with self.assertRaises(ValueError):
                visibility.main(args)
            queries.write_text("id,t\n01,3\n")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                visibility.main(args)
            result = json.loads(output.getvalue())
            self.assertEqual(result["counts"]["premature"], 1)
            self.assertEqual(result["counts"]["different"], 1)
            args.published = args.receipt
            with self.assertRaises(ValueError):
                visibility.main(args)

    def test_snapshot_panel_integrity(self):
        evidence = json.loads((evaluate.ROOT / "results.json").read_text())
        self.assertEqual(evaluate.summarize(evidence["files"]), evidence["pooled"])
        with self.assertRaises(ValueError):
            evaluate.summarize({})
        row = next(iter(evidence["files"].values()))["median"]
        row["premature"] = row["decisions"]
        with self.assertRaises(ValueError):
            evaluate.summarize(evidence["files"])
