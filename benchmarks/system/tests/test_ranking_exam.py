import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score

from ml_system.arena import exam, ranking_exam as rank


class RankingExam(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "case"
        self.path = self.root.parent / "pred.csv"
        self.spec = dict(
            family="trial",
            source="fixture",
            source_sha256="1" * 64,
            payload_sha256=["2" * 64],
            license="example",
            brief="Rank",
            unit="site",
            difficulty="small",
            constraint="CPU",
            margin=0.01,
            metric="ndcg",
            k=1,
        )
        self.cfg = dict(
            frame=pd.DataFrame(
                dict(
                    context=np.repeat([10, 11, 12, 13], 2),
                    item=[1, 2] * 4,
                    gain=[1, 0] * 4,
                )
            ),
            target="gain",
            query_columns=["context"],
            queries=np.repeat(["raw-a", "raw-b", "raw-c", "raw-d"], 2),
            held=[False] * 2 + [True] * 6,
            units=[0, 0, 1, 1, 1, 1, 2, 2],
            spec=self.spec,
            secret=b"t" * 32,
        )

    def test_reference(self):
        rng = np.random.default_rng(42)
        for size in (2, 3, 7, 23):
            for cutoff in (1, 3, 7, 41):
                for _ in range(8):
                    gain = rng.integers(0, 6, size=size)
                    gain[0] = 1
                    pred = rng.integers(-2, 3, size=size)
                    actual = rank.ndcg(gain, pred, cutoff)
                    ref = ndcg_score(
                        gain[None, :], pred[None, :], k=cutoff, ignore_ties=False
                    )
                    self.assertAlmostEqual(actual, ref, places=12)
                    self.assertEqual(actual, rank.ndcg(gain[::-1], pred[::-1], cutoff))
        self.assertAlmostEqual(rank.ndcg([1, 0, 0], [0, 0, 0], 1), 1 / 3)

    def test_seal_and_weights(self):
        pin = rank.pack(self.root, **self.cfg)
        self.assertEqual(rank.verify(self.root, pin)["held_requests"], 3)
        packet = self.root / "packet"
        card = json.loads((packet / "task.json").read_text())
        self.assertEqual(
            (card["metric"], card["direction"], card["k"]), ("ndcg", "maximize", 1)
        )
        a = pd.read_csv(packet / "query.csv")
        self.assertEqual(set(a), {"token", "request", "context", "item"})
        self.assertEqual(a.request.nunique(), 3)
        self.assertFalse(a.request.str.contains("raw-").any())
        self.assertTrue(
            set(a.request).isdisjoint(pd.read_csv(packet / "train.csv").request)
        )
        pred = (
            a[["token"]]
            .assign(score=np.where(a.context == 13, a.item, -a.item))
            .iloc[::-1]
        )
        pred.to_csv(self.path, index=False)
        self.assertEqual(rank.grade(self.root, pin, self.path)["score"], 0.5)
        for bad in [
            pred.assign(score=np.inf),
            pred.iloc[:-1],
            pred.assign(token="x"),
            pred.assign(extra=1),
        ]:
            bad.to_csv(self.path, index=False)
            with self.assertRaises(ValueError):
                rank.grade(self.root, pin, self.path)
        with self.assertRaises(FileNotFoundError):
            exam.grade(self.root, pin, self.path)
        (packet / "query.csv").write_text("oops")
        with self.assertRaises(ValueError):
            rank.verify(self.root, pin)

    def test_invalid_queries(self):
        f = self.cfg["frame"]
        for changes in (
            dict(queries=["a"] * 8),
            dict(queries=list("abcdefgh")),
            dict(frame=f.assign(item=0)),
            dict(frame=f.assign(gain=0)),
            dict(frame=f.assign(context=1)),
            dict(frame=f.assign(gain=-1)),
            dict(spec=self.spec | dict(k=True)),
            dict(units=[1] * 8),
            dict(
                decision_time=np.repeat([1, 2, 3, 4], 2),
                label_time=np.repeat([2, 3, 4, 5], 2),
            ),
        ):
            with self.assertRaises(ValueError):
                rank.pack(self.root, **(self.cfg | changes))
        self.assertFalse(self.root.exists())

    def test_combined_panel(self):
        pin = rank.pack(self.root, **self.cfg)
        numeric = {
            k: v for k, v in self.cfg.items() if k not in ("queries", "query_columns")
        }
        for duplicate in (True, False):
            other = self.root.parent / str(duplicate)
            numeric["spec"] = self.spec | dict(
                family="other",
                metric="mae",
                source_sha256="3" * 64,
                payload_sha256=["2" * 64 if duplicate else "4" * 64],
            )
            second = exam.pack(other, split="group", **numeric)
            cases = [(self.root, pin), (other, second)]
            if duplicate:
                with self.assertRaises(ValueError):
                    rank.panel(cases)
            else:
                self.assertEqual(rank.panel(cases), rank.panel(reversed(cases)))
                self.assertEqual(exam.panel(cases[1:]), rank.panel(cases[1:]))
