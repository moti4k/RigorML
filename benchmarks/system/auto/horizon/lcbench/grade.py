"""Score pinned LCBench decisions on archived test measurements, exporting task summaries only."""

import argparse
from pathlib import Path
from statistics import mean

from ml_system.auto import seal
from . import extract, replay


def audit(archive, predictions, pin):
    selected = seal.load(predictions, pin)
    if selected["sources"] != replay.sources():
        raise ValueError("Wrong selection procedure")
    data = selected["study"]
    if (
        len(data["seed_tasks"]) != 10
        or len(data["order"]) != 25
        or set(data["order"]) & set(data["seed_tasks"])
    ):
        raise ValueError("Bad task split")
    scores = extract.project(archive, test=True)
    records = []
    for name in data["order"]:
        row = data["decisions"][name]
        eligible = row["menus"]
        if len(eligible) != 125:
            raise ValueError("Incomplete task")
        results = {}
        for key in replay.NAMES:
            choices = [m["selected"][key] for m in eligible]
            values = [
                float(
                    scores[name][int(c["model"][1:]), extract.EPOCHS.index(c["epoch"])]
                )
                for c in choices
            ]
            results[key] = dict(
                test=mean(values), seconds=sum(c["seconds"] for c in choices)
            )
        brier = {
            key: mean(m[key + "_brier"] for m in eligible)
            for key in ("fixed", "growing")
        }
        records.append(
            dict(
                name=name,
                task=row["task"],
                results=results,
                brier=brier,
                complete_seconds=row["complete_seconds"],
            )
        )
    return dict(
        sources=selected["sources"],
        projection=selected["projection"],
        decision=pin,
        seed_tasks=data["seed_tasks"],
        initial_seconds=data["initial_seconds"],
        configs=data["configs"],
        records=records,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("choices", type=Path)
    cli.add_argument("--expect", required=True)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    print(seal.save(a.output, audit(a.archive, a.choices, a.expect)))
