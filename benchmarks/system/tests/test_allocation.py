"""Allocation invariants and historical policy regression checks."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import subprocess
from argparse import Namespace

from benchmarks.system.auto.allocation.review import review
from ml_system.auto import allocate, launch, odds, seal

CLOCK = datetime(2026, 1, 1, tzinfo=timezone.utc)
CTX = dict(
    domain="table",
    family="new-table",
    metric="log_loss",
    direction="min",
    baseline="linear",
)
HOST = dict(threads=2, ram_gib=4, vram_gib=0, gpus=0)


def job(name, seconds=100, **kw):
    return {
        **HOST,
        "host": "local",
        "id": name,
        "branch": name,
        "method": "forest",
        "seconds": seconds,
        "upside": 1.0,
        "prior_win": 0.25,
        **kw,
    }


def plan(*jobs, **kw):
    return dict(
        context=CTX,
        hosts={"local": HOST},
        candidates=jobs and list(jobs),
        active_seconds=300,
        reserve_seconds=60,
        **kw,
    )


def trial(family, candidate=0.2, split="a"):
    return dict(
        CTX,
        family=family,
        method="forest",
        control=0.5,
        candidate=candidate,
        margin=0.01,
        half_width=0.02,
        report="source-" + family,
        split_sha256=split * 64,
        panel="paired-development",
        traits={"r": 0.1},
    )


def result(report, **kw):
    return dict(
        id=report["queue"][0]["id"], wave=sha256(seal.encode(report)).hexdigest(), **kw
    )


class AllocationTest(unittest.TestCase):
    def test_deadline_and_host(self):
        spec = plan(
            job("late", 61),
            job("ok", 60),
            job("gpu", 10, gpus=1, vram_gib=1),
            deadline="2026-01-01T03:02:00+03:00",
        )
        a = allocate.allocate(spec, [], now=CLOCK)
        self.assertEqual(a["search_seconds"], 60)
        self.assertEqual([x["id"] for x in a["queue"]], ["ok"])
        self.assertEqual(
            a["skipped"], dict(late="delivery-reserve", gpu="host-capacity")
        )
        self.assertEqual(
            allocate.allocate(spec, [], now=CLOCK + timedelta(seconds=61))["status"],
            "hold",
        )
        with self.assertRaises(ValueError):
            allocate.allocate(dict(spec, deadline="2026-01-01"), [], now=CLOCK)

    def test_optimal_wave_manual_fast_and_unaffordable_pilot(self):
        spec = plan(
            job("s", 40),
            job("a", 120, upside=3),
            job("b", 120, upside=3),
            job("c", 200, upside=4),
        )

        def ids(mode):
            return [
                c["id"] for c in allocate.allocate(dict(spec, mode=mode), [])["queue"]
            ]

        self.assertEqual(ids("quality"), ["a", "b"])
        self.assertEqual(ids("fast"), ["s"])
        self.assertEqual(ids("manual"), [])
        spec["candidates"][3]["required"] = True
        self.assertEqual(ids("manual"), ["c"])
        spec["candidates"][2]["required"] = True
        for mode in ("manual", "quality", "fast"):
            self.assertEqual(ids(mode), [])
        with self.assertRaises(ValueError):
            allocate.allocate(
                plan(job("x", after_win="y"), job("y", after_win="x")), []
            )

    def test_novel_pilot_and_resume(self):
        spec = plan(job("x", required=True), job("large", 150, after_win="x"))
        first = allocate.allocate(spec, [], now=CLOCK)
        self.assertEqual(first["skipped"], {"large": "awaiting-positive-pilot"})
        for value, spent, expected in (
            (0.5, 30, "hold"),
            (0.3, 30, "ready"),
            (0.3, 100, "hold"),
        ):
            r = result(
                first,
                status="measured",
                seconds=spent,
                comparison=trial(CTX["family"], value),
            )
            chk = allocate.allocate(spec, [], previous=first, result=r, now=CLOCK)
            self.assertEqual(chk["spent_seconds"], spent)
            self.assertEqual(chk["status"], expected)
        for override in (
            dict(wave="x"),
            dict(id="y"),
            dict(comparison=trial("foreign")),
            dict(comparison=dict(trial("new-table"), panel="audit")),
        ):
            with self.assertRaises(ValueError):
                allocate.allocate(
                    spec, [], previous=first, result={**r, **override}, now=CLOCK
                )
        with self.assertRaises(ValueError):
            allocate.allocate(spec, [trial("extra")], previous=first, now=CLOCK)

    def test_caps_and_same_branch(self):
        spec = plan(
            job("a", branch="model"),
            job("b", branch="model"),
            branch_caps={"model": 150},
        )
        first = allocate.allocate(spec, [])
        self.assertEqual(len(first["queue"]), 1)
        second = allocate.allocate(
            spec, [], previous=first, result=result(first, status="stopped", seconds=80)
        )
        self.assertEqual(second["status"], "hold")
        self.assertIn("branch-cap", second["skipped"].values())

    def test_probabilities_are_conditional_and_experimental(self):
        rows = [
            trial("A"),
            trial("B", 0.5),
            trial("C", 0.7),
            trial("C", 0.7, split="d"),
            trial("new_table"),
            trial("D"),
            dict(trial("E"), baseline="new"),
        ]
        spec = plan(job("change"), exclude=["source-D"])
        first = allocate.allocate(spec, rows)["queue"][0]
        self.assertEqual(first["basis"], "assumption")
        self.assertEqual(
            first["evidence"]["trials"], dict(win=1, loss=2, inconclusive=1)
        )
        self.assertAlmostEqual(first["evidence"]["probability"]["win"], 1 / 3)
        self.assertEqual(
            allocate.allocate(dict(spec, use_estimates=True), rows)["queue"][0][
                "basis"
            ],
            "development",
        )
        self.assertIsNone(
            odds.estimate(odds.index(rows), dict(CTX, metric="rmse"), "forest")[
                "probability"
            ]
        )
        with self.assertRaises(ValueError):
            allocate.allocate(dict(spec, history="blind"), rows)
        with self.assertRaises(ValueError):
            odds.index([trial("A"), trial("A", 0.9)])

    def test_stop_group_and_record_cost(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            card = td / "card"
            digest = seal.save(
                card,
                dict(family=CTX["family"], domain="table", contract=CTX, seconds=15),
            )
            runner = dict(
                card_sha256=digest, data_sha256=digest, effort="card", workers=1
            )
            wave = allocate.allocate(plan(job("fit", runner=runner)), [])
            a = Namespace(
                wave=td / "wave",
                host="local",
                data=card,
                card=card,
                root=td / "job",
                expect=seal.save(td / "wave", wave),
            )
            with self.assertRaises(ValueError):
                launch.check(wave, "remote", datetime.now(timezone.utc))
            with self.assertRaises(ValueError):
                launch.check(
                    dict(wave, stop_search_at=CLOCK.isoformat()),
                    "local",
                    datetime.now(timezone.utc),
                )
            with (
                patch.object(subprocess, "Popen") as start,
                patch.object(launch.os, "killpg") as stop,
            ):
                start.return_value.pid = 125
                start.return_value.wait.side_effect = [
                    subprocess.TimeoutExpired("fit", 1),
                    -9,
                ]
                with self.assertRaises(TimeoutError):
                    launch.launch(a)
                stop.assert_called_once_with(125, launch.signal.SIGKILL)
                self.assertIn('"stopped"', (a.root / "result.json").read_text())
                a.root = td / "another"
                with self.assertRaisesRegex(ValueError, "already launched"):
                    launch.launch(a)
                self.assertEqual(start.call_count, 1)

    def test_allocation_records_replay(self):
        results = review()
        self.assertEqual(results["measurements"], 606)
        self.assertEqual([r["tasks"] for r in results["rounds"]], [14, 14])
        self.assertEqual(results["recommendation"], "hold")
