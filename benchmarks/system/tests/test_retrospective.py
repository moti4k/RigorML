"""The ten historical tasks must keep scope, unknown methods and absences visible."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from benchmarks.system.auto.retrospective import audit, boards


class Crosswalk(unittest.TestCase):
    def test_rebuild(self):
        snapshot = audit.scorecard.read(audit.HERE / "audit.json")
        result = audit.cohort()
        self.assertEqual(result, snapshot["kaggle"])
        self.assertEqual(
            (result["posts"], result["plans"], result["ranks"]), (47, 10, 0)
        )
        for case in result["cases"]:
            self.assertIsNone(case["official_rank"])
            self.assertEqual(
                {p["rank"] for p in case["posts"]} | set(case["missing_ranks"]),
                set(range(1, 11)),
            )
        top = snapshot["wunder"]["top"]
        self.assertEqual([x["final"] for x in top if x["references"]], [1, 10])
        self.assertEqual(sum(r["public_top_position"] is not None for r in top), 9)
        self.assertEqual(
            {n["kind"] for x in top for n in x["references"]}, {"secondary"}
        )

    def test_short_board(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "truncated.csv"
            p.write_text("final_rank,name,final_score\n1,baselinemax,0.69\n")
            with self.assertRaises(ValueError):
                audit.standings(p)

    def test_require_complete_board_and_exact_topic_team_pair(self):
        rows = [
            dict(
                CompetitionId="149921",
                Id=str(i),
                IsBenchmark="False",
                PrivateLeaderboardRank=str(i),
                PublicLeaderboardRank=str(i + 10),
                WriteUpForumTopicId="234" if i == 1 else "",
            )
            for i in range(1, 11)
        ]
        post = dict(
            kind="primary",
            contest="gemma-4-developer-agent",
            rank=1,
            team_id=1,
            url="https://example.org/234",
        )
        with patch.object(boards.solutions, "catalog", return_value=([post], {}, {})):
            result = boards.panel(rows)
            self.assertEqual(result["case-01"]["overlap"], 0)
            self.assertIsNone(result["case-02"]["overlap"])
            with self.assertRaisesRegex(ValueError, "Partial board"):
                boards.panel(rows[:-1])
            with self.assertRaisesRegex(ValueError, "Tied rank"):
                boards.panel(rows + rows[:1])
            for change in ({"Id": "40"}, {"WriteUpForumTopicId": "432"}):
                with self.assertRaisesRegex(ValueError, "Inconsistent"):
                    boards.panel([dict(rows[0], **change), *rows[1:]])
