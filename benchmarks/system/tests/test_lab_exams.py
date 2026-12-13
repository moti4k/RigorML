import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.system import lab_exams as exams


SEEDS = [41, 42, 43]
TASK = "leaf-classification"


class ExamTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.panel = self.root / "panel"

    def register(self):
        exams.register(self.panel, TASK, SEEDS, "candidate", "common contract")

    def run_dir(self, seed):
        return self.panel / "runs" / str(seed)

    def export(self, seeds=SEEDS):
        for seed in seeds:
            # Distinct independent jobs may yield identical deterministic predictions.
            (self.run_dir(seed) / "submission.csv").write_text("id,p\n1,0.5\n")

    def test_require_named_competition_and_distinct_seeds(self):
        for seeds in ([1, 2], [1, 2, 1], [1, 2, 3.], [1, 2, -3]):
            with self.assertRaises(ValueError):
                exams.register(self.panel, TASK, seeds, "candidate", "one fit")
        with self.assertRaises(ValueError):
            exams.register(self.panel, "unknown", SEEDS, "candidate", "one fit")
        self.register()
        with self.assertRaises(FileExistsError):
            self.register()

    def test_incomplete_or_unsealed_panel_cannot_start_grading(self):
        self.register()
        self.export(SEEDS[:2])
        with self.assertRaises(ValueError):
            exams.freeze(self.panel)
        self.assertFalse((self.panel / "frozen.json").exists())
        self.export(SEEDS[2:])
        with patch.object(exams, "check") as check, patch.object(exams, "_evaluate") as score:
            with self.assertRaises(ValueError):
                exams.grade(self.panel, self.root, self.root, self.root)
            check.assert_not_called()
            score.assert_not_called()
        receipt = exams.freeze(self.panel)
        self.assertEqual(receipt["distinct_exports"], 1)
        self.assertEqual(exams._sealed(self.panel)["registration"]["seeds"], SEEDS)
        with self.assertRaises(FileExistsError):
            exams.freeze(self.panel)

    def test_export_tampering_blocks_grader(self):
        self.register()
        self.export()
        exams.freeze(self.panel)
        (self.run_dir(42) / "submission.csv").write_text("id,p\n1,0.9\n")
        with patch.object(exams, "_evaluate") as score, self.assertRaises(ValueError):
            exams.grade(self.panel, self.root, self.root, self.root)
        score.assert_not_called()

    def test_job_reuse_registration_changes_and_stale_exports_are_rejected(self):
        self.register()
        self.export()
        a = self.run_dir(41) / "submission.csv"
        b = self.run_dir(42) / "submission.csv"
        os.utime(a, ns=(1, 1))
        with self.assertRaises(ValueError):
            exams.freeze(self.panel)
        self.export([41])
        b.unlink()
        b.hardlink_to(a)
        with self.assertRaises(ValueError):
            exams.freeze(self.panel)
        b.unlink()
        self.export([42])
        job = self.run_dir(42) / "job.json"
        original = job.read_bytes()
        duplicate = exams._read(self.run_dir(41) / "job.json")
        job.write_text(json.dumps({**duplicate, "seed": 42}))
        with self.assertRaises(ValueError):
            exams.freeze(self.panel)
        job.write_bytes(original)
        path = self.panel / "registration.json"
        path.write_text(json.dumps({**exams._read(path), "budget": "larger"}))
        with self.assertRaises(ValueError):
            exams.freeze(self.panel)

    def test_explicit_run_failure_is_counted_but_grader_error_aborts(self):
        self.register()
        self.export([41, 42])
        exams._write(self.run_dir(43) / "failure.json", {"reason": "timeout"})
        exams.freeze(self.panel)
        with patch.object(exams, "check", return_value={}), patch.object(exams, "_evaluate",
                                                                      side_effect=RuntimeError("dependency")):
            with self.assertRaises(RuntimeError):
                exams.grade(self.panel, self.root, self.root, self.root)
        self.assertFalse((self.panel / "grade.json").exists())
        frozen = exams._sealed(self.panel)
        self.assertEqual(frozen["runs"][-1]["status"], "timeout")
        records = [dict(**r, task=TASK, any_medal=r["status"] == "submitted") for r in frozen["runs"]]
        with patch.object(exams, "check", return_value={}), patch.object(exams, "_evaluate",
                                                                      return_value=dict(records=records)):
            result = exams.grade(self.panel, self.root, self.root, self.root)
            self.assertAlmostEqual(result["summary"]["any_medal_percent"], 200 / 3)
            with self.assertRaises(FileExistsError):
                exams.grade(self.panel, self.root, self.root, self.root)

    def test_medal_average_and_sem_across_complete_seeds_only(self):
        tasks = [TASK, "spooky-author-identification"]
        records = [dict(task=t, seed=s, run_id=f"{t}-{s}", any_medal=s == 41 or s == 42 and t == TASK)
                   for t in tasks for s in SEEDS]
        result = exams.summarize(tasks, SEEDS, records)
        self.assertEqual(result["per_seed_percent"], {"41": 100., "42": 50., "43": 0.})
        self.assertEqual(result["any_medal_percent"], 50.)
        self.assertAlmostEqual(result["sem_percentage_points"], 50 / math.sqrt(3))
        for bad in (records[:-1], [*records[:-1], {**records[-1], "any_medal": None}]):
            partial = exams.summarize(tasks, SEEDS, bad)
            self.assertIsNone(partial["any_medal_percent"])
            self.assertIsNone(partial["sem_percentage_points"])
            self.assertEqual(partial["unknown"], [dict(task=tasks[-1], seed=43)])
        for bad in (records + records[:1], [{**records[0], "any_medal": 1}],
                    [records[0], {**records[1], "run_id": records[0]["run_id"]}]):
            with self.assertRaises(ValueError):
                exams.summarize(tasks, SEEDS, bad)

    def test_receipt_reconciles_seeds_public_inputs_and_scores(self):
        self.register()
        self.export()
        exams.freeze(self.panel)
        public = self.root / "public"
        public.mkdir()
        for name in ("train.csv", "test.csv", "sample_submission.csv"):
            (public / name).write_text("public\n")
        model = Path(exams.__file__).resolve().parents[2] / "ml_system/fewshot.py"
        records = []
        for run in exams._sealed(self.panel)["runs"]:
            path = self.run_dir(run["seed"])
            exams._write(path / "entry.json", dict(seed=run["seed"], submission=run["sha256"],
                                                    inputs={p.name: exams._sha(p) for p in public.iterdir()},
                                                    model=exams._sha(model)))
            records.append({**run, "status": "graded", "task": TASK, "score": .5, "tier": None,
                            "any_medal": False})
        stub = dict(records=records, metric="log_loss", lower_is_better=True)
        with patch.object(exams, "check", return_value={}), patch.object(exams, "_evaluate", return_value=stub):
            exams.grade(self.panel, self.root, self.root, self.root)
        receipt = exams.leaf_receipt(self.panel, self.panel / "runs", public)
        self.assertEqual(receipt["summary"]["expected_runs"], 3)
        (public / "train.csv").write_text("different\n")
        with self.assertRaises(ValueError):
            exams.leaf_receipt(self.panel, self.panel / "runs", public)


if __name__ == "__main__":
    unittest.main()
