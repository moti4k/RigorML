"""An old leaderboard or CV summary cannot establish who was in a training fold."""

import csv
import json
import unittest

from ml_system.auto import paired_oof, split_audit
from ml_system.studio import review
from benchmarks.system.tests import test_continue as helpers


class SplitAudit(unittest.TestCase):
    call = helpers.Continue.call
    setUp = helpers.Continue.setUp

    def write(self, rows, boundary="grouped-forward"):
        path = self.base / "indices.csv"
        with path.open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(split_audit.FIELDS)
            for record in rows:
                out.writerow(["d", "s", "1", *record])
        return (
            "--assignments",
            path,
            "--boundary",
            boundary,
            "--split-id",
            "s",
            "--assignment-count",
            len(rows),
            "--control",
            "old",
        )

    def test_detect_all_three_and_quarantine(self):
        rows = [
            [0, "fit", "u", "hiddenGroup", 1, 2],
            [0, "dev", "u", "hiddenGroup", 1, 2],
            [0, "dev", "v", "hiddenGroup", 2, 3],
        ]
        (self.project / "trials.json").write_text(
            json.dumps([helpers.row(), helpers.row("new", 0.0001234)])
        )
        dst = self.base / "first"
        result = self.call(*self.write(rows), "--probe", "Tune model", "--save", dst)
        stored = json.loads(dst.read_bytes())
        self.assertEqual(stored["brief"]["deferred"]["test"], "Tune model")
        self.assertEqual(result["next"], split_audit.REPAIR)
        self.assertEqual(
            result["split_audit"]["counts"],
            dict(reused_units=1, seen_group_rows=2, late_fit_labels=1),
        )
        self.assertEqual(stored["comparison"]["groups"], [])
        self.assertEqual(len(stored["trials"]), 2)
        view = review.snapshot((dst, result["receipt"], False))
        self.assertEqual(view["boundary"]["violations"], 1)
        self.assertNotIn("hiddenGroup", json.dumps(stored))
        self.assertNotIn("0.0001234", json.dumps(view))
        self.assertEqual(view["pairs"], [])
        previous = ("--previous", dst, "--expect", result["receipt"])
        self.call(*previous, ok=False)
        self.assertTrue(
            self.call(*previous, *self.write(rows))["split_audit"]["violations"]
        )
        self.call(*previous, *self.write(rows, "grouped"), ok=False)
        rows[-1][-1] = 10
        self.call(*previous, *self.write(rows), ok=False)

    def test_clocks_are_strict_and_local_to_each_fold(self):
        rows = [
            [0, "fit", "u", "a", 0, 10],
            [0, "dev", "v", "a", 10, 11],
            [1, "fit", "v", "a", 10, 11],
            [1, "dev", "w", "a", 12, 13],
        ]
        result = self.call(*self.write(rows, "forward"))["split_audit"]
        self.assertEqual(result["violations"], 1)
        self.assertEqual(result["examples"][0]["fold"], "0")
        self.assertEqual(result["counts"], dict(reused_units=0, late_fit_labels=1))
        self.assertEqual(
            self.call(*self.write(rows, "grouped"))["split_audit"]["violations"], 2
        )
        rows[0][-1] = 9
        self.assertEqual(
            self.call(*self.write(rows, "forward"))["split_audit"]["violations"], 0
        )

    def test_reject_incomplete_or_conflicting_export(self):
        good = [[0, "fit", "u", "a", 0, 1], [0, "dev", "v", "b", 2, 3]]
        for rows in [
            good[:1],
            good + good,
            good + [[1, "fit", "v", "a", 3, 5], [1, "dev", "w", "c", 8, 9]],
            good + [[0, "test", "z", "a", 3, 5]],
            good + [[0, "dev", "z", "", 3, 5]],
            good + [[0, "dev", "z", "a", 4, 3]],
            good + [[0, "dev", "z", "a", 4, "nan"]],
        ]:
            self.call(*self.write(rows), ok=False)
        flags = self.write(good)
        self.call(*flags, "--assignment-count", 3, ok=False)
        self.call(*flags, "--split-id", "different", ok=False)
        self.call("--boundary", "forward", ok=False)
        self.call("--assignments", flags[1], ok=False)
        for kw in [dict(seed=2), dict(fold=1), dict(data_id="elsewhere")]:
            (self.project / "trials.json").write_text(json.dumps([helpers.row(**kw)]))
            self.call(*flags, ok=False)

    def test_prediction_membership_and_dependence(self):
        rows = []
        for i in range(4):
            rows.extend(
                [
                    [i // 2, "dev", f"u{i}", f"p{i // 2}", "", ""],
                    [1 - i // 2, "fit", f"u{i}", f"p{i // 2}", "", ""],
                ]
            )
        predictions = self.base / "predictions.csv"

        def export(flip=False):
            with predictions.open("w", newline="") as stream:
                out = csv.writer(stream)
                out.writerow(paired_oof.FIELDS)
                for i in range(4):
                    out.writerow(
                        [
                            "d",
                            "s",
                            1,
                            "old",
                            "new",
                            "oof",
                            "accuracy",
                            f"u{i}",
                            (1 - i // 2 if flip else i // 2),
                            "yes",
                            "no",
                            "yes",
                        ]
                    )

        extra = ("--paired-oof", predictions, "--metric", "accuracy", "--oof-count", 4)
        export()
        dst = self.base / "review"
        result = self.call(*self.write(rows, "grouped"), *extra, "--save", dst)
        self.assertIsNone(result["paired_oof"]["standard_error"])
        self.assertEqual(result["paired_oof"]["next"], "verify_blocks")
        self.assertIsNone(review.snapshot((dst, result["receipt"], False))["oof"]["se"])
        for row in rows:
            row[3] = row[2]
        self.assertEqual(
            self.call(*self.write(rows, "grouped"), *extra)["paired_oof"]["next"],
            "confirm_on_fresh_units",
        )
        export(True)
        self.call(*self.write(rows, "grouped"), *extra, ok=False)
        export()
        rows.append([0, "dev", "extra", "p", "", ""])
        self.call(*self.write(rows, "grouped"), *extra, ok=False)
        rows[-1] = [0, "fit", "u1", "u1", "", ""]
        self.assertIsNone(self.call(*self.write(rows, "grouped"), *extra)["paired_oof"])
