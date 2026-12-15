"""Verify the stored decision hashes and count each panel task once."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent


def digest(row):
    return sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()


def summary(panel):
    records = panel["results"]
    before = [{k: v for k, v in row.items() if k not in ("starter", "loss")} for row in records]
    if digest(before) != panel["receipt"]:
        raise ValueError("The selection trace differs from its stored receipt")
    groups = defaultdict(dict)
    for row in records:
        pair = (row["name"], row["seed"])
        if row["arm"] in groups[pair]:
            raise ValueError("Duplicate arm")
        groups[pair][row["arm"]] = row
    output = {}
    for left, right in (("adaptive", "starter"), ("adaptive", "single"), ("transfer", "adaptive")):
        tasks = defaultdict(list)
        for (name, _), arms in groups.items():
            if (
                set(arms) != {"adaptive", "single", "transfer"}
                or len({a["starter"] for a in arms.values()}) != 1
            ):
                raise ValueError("Unmatched starter or missing comparison")
            value = arms[left]["loss"]
            base = arms[right]["loss"] if right in arms else arms[left]["starter"]
            tasks[name].append(200 * (base - value) / (base + value) if value + base else 0)
        scores = {k: mean(v) for k, v in tasks.items()}
        verdicts = Counter("win" if x > 0.5 else "loss" if x < -0.5 else "tie" for x in scores.values())
        output[f"{left}_vs_{right}"] = dict(
            count=dict(verdicts), mean_points=mean(scores.values()), points=scores
        )
    return dict(
        records=len(records),
        splits=len(groups),
        history=panel["ledger_rows"],
        reordered=sum(d["transfer"]["sequence"] != d["adaptive"]["sequence"] for d in groups.values()),
        contrasts=output,
    )


def main():
    panel = json.loads((HERE / "rounds.json").read_bytes())
    transfer = json.loads((HERE / "results.json").read_bytes())
    if digest(transfer["choice"]) != transfer["receipt"]:
        raise ValueError("Different week-one receipt")
    selected = transfer["choice"]["selected"]
    scores = transfer["audit"]
    print(
        json.dumps(
            dict(
                **summary(panel),
                selected=selected,
                conditional_gain=scores["frequency"]["log_loss"] - scores[selected]["log_loss"],
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
