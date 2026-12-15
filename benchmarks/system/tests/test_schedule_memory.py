"""Inject a known reversal to exercise activation and restoration end to end."""

from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from ml_system.auto import memory, open_search, research


class Memory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.registry = self.root / "registry"
        self.order = ["usual", "double"]
        self.initial = memory.init(self.registry)
        self.ids = self.initial["receipt"]
        self.cards = {}
        self.history = []
        for i in range(13):
            path = self.root / str(i)
            path.mkdir()
            x = np.arange(1, 181) + i * 201
            data = path / "source.csv"
            pd.DataFrame(dict(x=x, target=x * (2 if i < 7 else 1))).to_csv(
                data, index=False
            )
            card = dict(
                goal="Forecast the unit cost",
                unit="one item",
                family=f"series-{i}",
                known_at="before purchase",
                domain="table",
                purpose="competition",
                data_origin="fixture",
                failure_cost="error per unit",
                seconds=30,
                trials=2,
                contract=dict(
                    task="regression",
                    metric="mae",
                    target="target",
                    split="iid",
                    seed=481,
                ),
            )
            self.cards[i] = memory.case(data, card)
            if i == 0:
                ticket = self.study(i, "active")
                self.history.append((path / "active" / "final.json", ticket))

    def study(self, i, arm):
        path = self.root / str(i)
        data = path / "source.csv"
        card = self.cards[i]["card"]
        d = open_search.design(data, card)
        out = path / arm
        x = d.x.x.iloc[np.r_[d.check, d.audit]].to_numpy()

        def proposal(name, t):
            f = path / (name + ".csv")
            pd.DataFrame(dict(token=open_search.tokens(d), prediction=x * t)).to_csv(
                f, index=False
            )
            return name, Path(__file__), f

        native = proposal("native", 0)
        if arm == "active":
            start = research.start(out, data, card, native, mode="blind")
            strategy = "double"
        else:
            with patch("ml_system.auto.inquiry.complementary", return_value=[]):
                start = research.start(
                    out, data, card, native, registry=(self.registry, self.ids), arm=arm
                )
            (strategy,) = start["schedule"]["try_first"]
        entries = [native, proposal(strategy, 2 if strategy == "double" else 1)]
        ideas = {
            strategy: dict(
                strategy=strategy, change="Alter slope", reject="No lower error"
            )
        }
        done = research.develop(out, data, start["receipt"], entries, ideas)["receipt"]
        if arm == "active":
            return research.audit(out, data, done, entries)["report"]
        with self.assertRaisesRegex(ValueError, "memory lock"):
            research.audit(out, data, done, entries)
        return out, data, done

    def stage(self, first):
        cases = [self.cards[i] for i in range(first, first + 6)]
        old = self.ids
        monitor = first > 1
        if monitor:
            with self.assertRaisesRegex(ValueError, "original independent"):
                memory.stage(self.registry, old, cases, self.order[::-1], monitor=True)
        self.ids = memory.stage(
            self.registry,
            old,
            cases,
            self.order,
            [] if monitor else self.history,
            monitor=monitor,
        )["receipt"]
        with self.assertRaisesRegex(ValueError, "Stale"):
            memory.store(self.registry, old)

    def trials(self, first):
        self.stage(first)
        pairs = [
            self.study(i, arm)
            for i in range(first, first + 6)
            for arm in ("candidate", "reference")
        ]
        with self.assertRaisesRegex(ValueError, "Missing trial"):
            memory.lock(self.registry, self.ids, pairs[:-1])
        sealed = memory.lock(self.registry, self.ids, pairs)
        with self.assertRaisesRegex(ValueError, "exact sealed"):
            memory.judge(self.registry, sealed["receipt"], pairs[:-1])
        result = memory.judge(self.registry, sealed["receipt"], pairs)
        self.ids = result["receipt"]
        return result

    def test_roll_back_on_disjoint_regression(self):
        active = self.trials(1)
        self.assertEqual(active["last"]["action"], "activate")
        self.assertEqual(active["last"]["comparison"]["wins"], 6)
        self.assertNotEqual(active["active"], self.initial["active"])
        self.assertEqual(active["fallback"], self.initial["active"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            memory.stage(
                self.registry,
                self.ids,
                [self.cards[i] for i in range(1, 7)],
                self.order,
                monitor=True,
            )
        restored = self.trials(7)
        self.assertEqual(restored["last"]["comparison"]["losses"], 6)
        self.assertEqual(restored["last"]["action"], "rollback")
        self.assertEqual(restored["active"], self.initial["active"])
        self.assertIsNone(restored["fallback"])
        self.assertEqual(
            memory.store(self.registry, self.ids)["active"], memory.initial()
        )

    def test_abort_quarantines_all_declared_cases(self):
        self.stage(1)
        receipt = memory.abort(self.registry, self.ids, "Lost a forecast")
        self.assertEqual(receipt["active"], self.initial["active"])
        self.ids = receipt["receipt"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.stage(1)

    def test_relabelled_history_and_tamper(self):
        raw = pd.read_csv(self.root / "0" / "source.csv").iloc[::-1]
        alias = self.root / "aliased.csv"
        raw.assign(target=1 + raw.target).to_csv(alias, index=False)
        self.cards[3] = memory.case(alias, self.cards[3]["card"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.stage(1)
        with sqlite3.connect(self.registry / "policies.sqlite") as db:
            db.execute(
                "UPDATE events SET body=replace(cast(body as text),'init','edit')"
            )
        with self.assertRaisesRegex(ValueError, "Stale"):
            memory.store(self.registry, self.ids)

    def test_negative_and_neutral(self):
        rule = dict(
            neighbors=5,
            history=[
                dict(profile=[0], family="a", strategy="usual", vote=-1),
                dict(profile=[1], family="b", strategy="double", vote=0),
            ],
        )
        self.assertEqual(memory.rank(rule, [0], self.order)["order"], self.order[::-1])
        self.assertEqual(memory.contrast([(1, 1)] * 6)["interval"], [0, 0])
        self.assertEqual(memory.contrast([(0.1, 0.2)] * 6, True)["wins"], 6)

    def test_ranking_treats_higher_as_better(self):
        rule = dict(scope=["ranking", "ndcg10", "group"])
        trial = dict(
            phase="challenge",
            candidate=rule,
            reference=memory.initial(),
            order=self.order,
            cases={},
        )
        cases = {
            i: dict(reference=dict(score=0.5), candidate=dict(score=0.75))
            for i in range(6)
        }
        state = memory.resolve(dict(pending=trial, used=[]), cases)
        self.assertEqual(state["last"]["action"], "activate")
