"""Reconcile reported rank changes and linked openers without storing team names."""

import argparse
import csv
import json
from pathlib import Path
from ml_system.auto.seal import sha
from ml_system.campaign import solutions


def panel(rows):
    tasks = json.loads(
        (
            solutions.ROOT.parent / "cohort-submission-deadline-20261210.json"
        ).read_bytes()
    )["selected"]
    entrants = {x["id"]: {} for x in tasks}
    for r in rows:
        event = r["CompetitionId"]
        if event not in entrants or r["IsBenchmark"] != "False":
            continue
        pos = r["PrivateLeaderboardRank"]
        if not pos.isdigit() or not 1 <= int(pos) <= 10:
            continue
        pos = int(pos)
        if pos in entrants[event]:
            raise ValueError("Tied rank, explicit review needed")
        entrants[event][pos] = (
            int(r["Id"]),
            int(r["PublicLeaderboardRank"]) if r["PublicLeaderboardRank"] else None,
            r["WriteUpForumTopicId"],
        )
    documents, _, _ = solutions.catalog()
    result = {}
    for t in tasks:
        slate = entrants[t["id"]]
        if slate and set(slate) != set(range(1, 11)):
            raise ValueError("Partial board")
        linked = {
            r["rank"]: (r["team_id"], r["url"].split("/")[-1])
            for r in documents
            if r["kind"] == "primary" and r["contest"] == t["slug"]
        }
        if linked != {k: (tid, topic) for k, (tid, _, topic) in slate.items() if topic}:
            raise ValueError("Inconsistent topic, team or final position")
        public = [slate[k][1] for k in sorted(slate)]
        result[t["case"]] = dict(
            slug=t["slug"],
            public_rank_in_final_order=public,
            overlap=sum(v <= 10 for v in public)
            if public and None not in public
            else None,
            linked=sorted(linked),
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("teams", type=Path)
    path = cli.parse_args().teams
    if (
        sha(path)
        != json.loads((solutions.ROOT / "meta-2431.json").read_bytes())["files"][
            "Teams"
        ]
    ):
        raise ValueError("Different Meta Kaggle snapshot")
    with path.open(encoding="utf-8-sig", newline="") as f:
        print(json.dumps(panel(csv.DictReader(f)), indent=2))
