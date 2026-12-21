"""Synthetic exercise of response validation. No participant observations."""

import unittest
from pathlib import Path

from benchmarks.system.auto.first_use import summary as field


class FirstUse(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            id="a" * 24,
            language="en",
            version=field.VERSION,
            seconds=38,
            approvals=1,
            questionsCount=2,
            manual=0,
            done=True,
            metric=2,
            evidence=3,
            transfer=4,
            score=0.1,
        )

    def test_denominators(self):
        stop = dict(
            id="b" * 24,
            language="ru",
            version=field.VERSION,
            seconds=2,
            approvals=0,
            questionsCount=0,
            manual=1,
            done=False,
            reason=2,
        )
        result = field.summary([self.row, stop], 3)
        self.assertEqual(result["no_export"], 1)
        self.assertEqual(result["responses"]["all_correct"], 0)
        self.assertEqual(result["responses"]["median_seconds_all"], 20)
        self.assertEqual(result["responses"]["median_seconds_success"], 38)
        self.assertEqual(result["responses"]["action_totals_all"]["manual"], 1)
        self.assertIsNone(result["by_language"]["ru"]["median_seconds_success"])
        self.assertNotIn(self.row["id"], str(result))
        self.assertIsNone(field.summary([], 0)["responses"]["median_seconds_all"])

    def test_reject_duplicates_version_skew_and_unexpected_fields(self):
        self.assertIn(
            field.VERSION, Path(field.__file__).with_name("index.html").read_text()
        )
        for patch in [
            dict(version="other"),
            dict(score=float("nan")),
            dict(transcript=""),
            dict(manual=True),
            dict(evidence=9),
            dict(seconds=-1),
        ]:
            with self.assertRaises(ValueError):
                field.summary([self.row | patch], 1)
        with self.assertRaises(ValueError):
            field.summary([self.row, self.row], 2)
        with self.assertRaises(ValueError):
            field.summary([self.row], 0)
