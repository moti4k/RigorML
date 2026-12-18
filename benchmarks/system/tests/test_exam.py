import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from ml_system.arena.exam import grade, pack, panel, verify


class Exam(unittest.TestCase):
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
            license="fixture",
            brief="Forecast",
            unit="day",
            difficulty="small",
            constraint="CPU",
            margin=0.01,
            metric="mae",
        )
        self.config = dict(
            frame=pd.DataFrame(dict(x=range(6), y=[0, 1, 1, 0, 0, 1])),
            target="y",
            held=[False] * 3 + [True] * 3,
            units=[1, 1, 2, 3, 3, 4],
            split="group",
            spec=self.spec,
            secret=hashlib.sha256(b"fixture only").digest(),
        )

    def build(self, **changes):
        return pack(self.root, **(self.config | changes))

    def preds(self):
        return pd.read_csv(self.root / "packet/query.csv")[["token"]].iloc[::-1]

    def test_isolation(self):
        pin = self.build()
        packet = self.root / "packet"
        self.assertEqual(
            set(p.name for p in packet.iterdir()),
            {"train.csv", "query.csv", "task.json"},
        )
        self.assertEqual(list(pd.read_csv(packet / "query.csv")), ["token", "x"])
        self.assertNotIn("source", json.loads((packet / "task.json").read_text()))
        self.assertEqual(verify(self.root, pin)["held_units"], 2)
        with self.assertRaises(ValueError):
            self.build()
        with self.assertRaises(ValueError):
            verify(self.root, "0" * 64)
        (packet / "leak").symlink_to(self.root / "answers.csv")
        with self.assertRaises(ValueError):
            verify(self.root, pin)
        (packet / "leak").unlink()
        (packet / "query.csv").write_text("changed")
        with self.assertRaises(ValueError):
            verify(self.root, pin)

    def test_equal_units(self):
        pin = self.build()
        self.preds().assign(prediction=0).to_csv(self.path, index=False)
        self.assertEqual(grade(self.root, pin, self.path)["score"], 0.5)
        for text in [
            self.path.read_text().replace(",0\n", ",0,1\n"),
            self.path.read_text().replace(",0\n", ",inf\n"),
            "token,prediction\n",
        ]:
            self.path.write_text(text)
            with self.assertRaises(ValueError):
                grade(self.root, pin, self.path)

    def test_purge(self):
        cfg = dict(split="time", decision_time=list(range(0, 12, 2)))
        with self.assertRaises(ValueError):
            self.build(**cfg, label_time=list(range(2, 14, 2)))
        pin = self.build(
            **cfg,
            label_time=list(range(1, 13, 2)),
            spec=self.spec | dict(metric="rmse")
        )
        self.preds().assign(prediction=0).to_csv(self.path, index=False)
        self.assertAlmostEqual(
            grade(self.root, pin, self.path)["score"], math.sqrt(0.5)
        )

    def test_classification(self):
        pin = self.build(spec=self.spec | dict(metric="log_loss"))
        pred = self.preds().assign(p0=0.25, p1=0.75)
        pred.to_csv(self.path, index=False)
        self.assertAlmostEqual(
            grade(self.root, pin, self.path)["score"], -0.5 * math.log(0.25 * 0.75)
        )
        for bad in [
            pred.assign(p0=0.5),
            pred.assign(p0=-1, p1=2),
            pred.assign(token="anything"),
            pred.iloc[:-1],
            pred.rename(columns={"p1": "P1"}),
        ]:
            bad.to_csv(self.path, index=False)
            with self.assertRaises(ValueError):
                grade(self.root, pin, self.path)

    def test_leaks(self):
        f = self.config["frame"]
        for changes in [
            dict(frame=f.assign(x=[" 3.0", 1, 2, 3, 4, 5])),
            dict(units=[1, 2, 3, 3, 4, 5]),
            dict(held=[0, 0, 0, 1, 1, 1]),
            dict(
                spec=self.spec | dict(metric="log_loss"),
                frame=f.assign(y=[0, 1, 1, 2, 0, 1]),
            ),
            dict(secret=b"bad"),
            dict(frame=f.assign(token="x")),
            dict(spec=self.spec | dict(payload_sha256=[])),
        ]:
            with self.assertRaises(ValueError):
                self.build(**changes)

    def test_panel(self):
        cases = [(self.root, self.build())]
        for i, changes in enumerate(
            [
                dict(family="other", source_sha256="f" * 64),
                dict(
                    family=" TRIAL ", source_sha256="a" * 64, payload_sha256=["b" * 64]
                ),
                dict(family="new", source_sha256="c" * 64, payload_sha256=["d" * 64]),
            ]
        ):
            self.root = self.root.parent / str(i)
            other = (self.root, self.build(spec=self.spec | changes))
            if i < 2:
                with self.assertRaises(ValueError):
                    panel(cases + [other])
            else:
                self.assertEqual(panel(cases + [other]), panel([other] + cases))
