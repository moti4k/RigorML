"""Cross-check ten archived plans against the new, independently linked author reports."""

import csv
import json
from pathlib import Path

from ml_system.campaign import scorecard, solutions, effects
from ml_system.auto.seal import sha

HERE = Path(__file__).parent
# Four-decimal public display on the competition landing page, in displayed order.
PUBLIC = (
    "Gargantua",
    "baselinemax",
    "air_chair",
    "cooler_team_name",
    "opiumfive",
    "Order_of_the_Orb",
    "Mech_Korolya_Artura",
    "blanc",
    "laol777",
    "musya",
)
FINALS = "https://github.com/kukhtik/alfa-connectome-research/blob/8304f23ed065b9be17a40fe49ff8b8041bf2275c/appendix/finals_standings.csv"


def standings(path):
    references = scorecard.read(scorecard.ROOT / "connectome-references.json")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 10 or [int(r["final_rank"]) for r in rows[:10]] != list(
        range(1, 11)
    ):
        raise ValueError("Incomplete final standings")
    top = []
    for item in rows[:10]:
        team = item["name"]
        place = int(item["final_rank"])
        nodes = []
        for r in references:
            if r["rank"] != place:
                continue
            if r["team"] != team or r["rank_evidence"] != FINALS + f"#L{place + 1}":
                raise ValueError("Team or rank changed")
            nodes += r["nodes"]
        top.append(
            dict(
                final=place,
                team=team,
                score=float(item["final_score"]),
                public_top_position=PUBLIC.index(team) + 1 if team in PUBLIC else None,
                references=[
                    dict(method=n["method"], kind=n["evidence_kind"], url=n["evidence"])
                    for n in nodes
                ],
            )
        )
    if len({r["team"] for r in top}) != 10:
        raise ValueError("Duplicate finalists")
    return dict(
        final_source=FINALS,
        source_hash=sha(path),
        public_source="https://wundernn.io/",
        public_order=PUBLIC,
        top=top,
    )


def cohort():
    result = scorecard.build()
    if result != scorecard.read(scorecard.ROOT / "reports/scorecard-c69.json"):
        raise ValueError("Archived scorecard differs")
    rows, _, _ = solutions.catalog()
    claims = effects.checked_effects()
    cases = []
    for entry in result["cases"]:
        receipt = scorecard.read(scorecard.ROOT / entry["plan"])
        if (
            receipt["plan_sha256"] != entry["plan_sha256"]
            or receipt["status"] != "committed"
            or receipt["tool_audit"]["unexpected_item_types"]
        ):
            raise ValueError("Missing or altered blind receipt")
        slug = entry["slug"]
        papers = sorted(
            (r for r in rows if r["kind"] == "primary" and r["contest"] == slug),
            key=lambda r: r["rank"],
        )
        ranks = sorted({r["rank"] for r in papers})
        cases.append(
            dict(
                case=entry["case"],
                contest=slug,
                model=receipt["model"],
                plan=entry["plan_sha256"],
                scope=entry["scope"],
                official_rank=entry["rank"],
                missing_ranks=sorted(set(range(1, 11)) - set(ranks)),
                comparisons=sum(c["contest"] == slug for c in claims),
                posts=[
                    dict(
                        rank=r["rank"],
                        url=r["url"],
                        message=r["message"],
                        opener=r["opener"],
                        methods=sorted(r["methods"]),
                    )
                    for r in papers
                ],
            )
        )
    return dict(
        plans=result["verified_plans"],
        ranks=result["official_ranks"],
        registry=solutions.REGISTER,
        posts=sum(len(c["posts"]) for c in cases),
        cases=cases,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standings", type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(kaggle=cohort(), wunder=standings(args.standings)), indent=2))
