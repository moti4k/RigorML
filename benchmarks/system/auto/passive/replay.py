"""Verify the stored daily report and pool scenarios by decision counts."""

from pathlib import Path
import json
import sys
import math
from ml_system.auto.seal import load
from .evaluate import sources, HERE, DATES, SIZES

REPORT = "2a8824d2e126b41344e6579c6fb81b8acfdfd93bb0253b307f58f7a1063d0232"


def pool(rows):
    counts = [
        "actions",
        "known",
        "unresolved",
        "changed",
        "hits",
        "optimistic",
        "hit_marks",
        "miss_marks",
    ]
    for row in rows:
        if (
            not 0
            <= row["hit_marks"]
            <= row["hits"]
            <= row["optimistic"]
            <= row["known"] - row["changed"]
            or not 0 <= row["miss_marks"] <= row["known"] - row["hits"]
            or row["actions"] != row["known"] + row["unresolved"]
            or any(type(row[c]) is not int or row[c] < 0 for c in counts)
        ):
            raise ValueError("Inconsistent outcome counts")
    out = {k: sum(r[k] for r in rows) for k in counts}
    for key, den in (
        ("move_hit", "hit_marks"),
        ("move_miss", "miss_marks"),
        ("hit_markout", "hit_marks"),
    ):
        out[key] = (
            sum(r[key] * r[den] for r in rows if r[den]) / out[den]
            if out[den]
            else None
        )
    return out


def verify(result):
    if (
        result["sources"] != sources()
        or result["schema"] != "rigorml.volume/1"
        or set(result["assets"]) != set(SIZES)
    ):
        raise ValueError("Unexpected report")
    all_days = []
    for asset in result["assets"].values():
        days = asset["days"]
        forecast = asset["forecast"]
        if (
            set(days) != set(DATES)
            or set(forecast["test"]) != set(DATES[2:])
            or forecast["train"]
            != sum(days[t]["scenarios"]["signal-250"]["known"] for t in DATES[:2])
        ):
            raise ValueError("Unexpected date split")
        for date, r in forecast["test"].items():
            data = days[date]["scenarios"]["signal-250"]
            q = forecast["prevalence"]
            p = data["hits"] / data["known"]
            if r["n"] != data["known"] or not math.isclose(
                r["rate"]["brier"], p * (1 - q) ** 2 + (1 - p) * q * q
            ):
                raise ValueError("Inconsistent prevalence baseline")
            for model in ("rate", "logistic"):
                b = r[model]["buckets"]
                if sum(v["n"] for v in b) != r["n"] or not math.isclose(
                    sum(v["n"] * v["rate"] for v in b), data["hits"]
                ):
                    raise ValueError("Inconsistent probability counts")
        all_days.extend(days.values())
    scenarios = {
        f"{k}-{d}": pool([r["scenarios"][f"{k}-{d}"] for r in all_days])
        for k in ("signal", "opposite")
        for d in (250, 750)
    }
    return dict(
        prints=sum(r["prints"] for r in all_days),
        quotes=sum(r["quotes"] for r in all_days),
        scenarios=scenarios,
    )


if __name__ == "__main__":
    path, token = sys.argv[1:] if len(sys.argv) > 1 else (HERE / "results.json", REPORT)
    print(json.dumps(verify(load(Path(path), token)), indent=2, allow_nan=False))
