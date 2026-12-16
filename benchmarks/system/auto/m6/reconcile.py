"""Recompute the original submissions from paper inputs, after freezing our own forecasts."""

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd
import numpy as np

from ml_system.auto import seal
from .study import outcomes, prices, risk

ARCHIVE = {
    "Score compute.Rdata": "ac12d3f675b164e004fef539b7c92e3732d098010b0b78f20a7e63a8bc3c11f9",
    "summary_leaderboard.xlsx": "8d35b66b476be7587e574a08bfa83f550778639b0c69ff1bc790ccfde15f9bf4",
    "submissions.csv": "2615d352d04b19b99c0bba91da9bb835403580b5253b539ca75f429ea0408001",
}


def table(path):
    with zipfile.ZipFile(path) as book:
        strings = [
            "".join(a.itertext())
            for a in ET.fromstring(book.read("xl/sharedStrings.xml"))
        ]
        data = ET.fromstring(book.read("xl/worksheets/sheet7.xml")).find("{*}sheetData")
        for row in data:
            cells = {}
            for cell in row:
                x = cell.findtext("{*}v")
                if x is not None:
                    cells[cell.get("r").rstrip("0123456789")] = (
                        strings[int(x)] if cell.get("t") == "s" else x
                    )
            yield cells


def reconcile(root):
    panel = prices(root)
    folder = root / "IJF paper"
    for name, pin in ARCHIVE.items():
        if seal.sha(folder / name) != pin:
            raise ValueError(f"Wrong artifact {name}")
    results = table(folder / "summary_leaderboard.xlsx")
    header = next(results)
    labels = "BCDEFGHIJKLM"
    if [header[c] for c in labels] != [f"M{i + 1}" for i in range(12)]:
        raise ValueError("Unexpected columns")
    archived = {}
    overall = []
    for row in results:
        if not row.get("A"):
            continue
        token = row["A"][:8]
        for i, col in enumerate(labels):
            if row.get(col, "NA") != "NA":
                key = (token, i + 1)
                if key in archived:
                    raise ValueError("Duplicate reference")
                archived[key] = float(row[col])
        if row.get("R", "NA") != "NA" and row.get("W", "NA") != "NA":
            overall.append((int(float(row["W"])), float(row["R"])))
    sub = pd.read_csv(folder / "submissions.csv", dtype={"Team": str})
    sub = sub[sub.Evaluation != "Trial run"].copy()
    sub["period"] = sub.Evaluation.str.extract(r"^(\d+)", expand=False).astype(int)
    scores = {}
    truth = [outcomes(panel, i) for i in range(12)]
    for (team, period), rows in sub.groupby(["Team", "period"]):
        rows = rows.set_index("Symbol").sort_index()
        if list(rows.index) != list(panel.columns) or not 1 <= period <= 12:
            raise ValueError("Invalid submission")
        scores[team, period] = risk.rps(
            rows[[f"Rank{i}" for i in range(1, 6)]].to_numpy(), truth[period - 1]
        )
    common = set(archived) & set(scores)
    import rdata

    raw = rdata.read_rda(folder / "Score compute.Rdata")["score_summary"]
    exact = {}
    for entry in raw.itertuples():
        if entry.pid != "Global":
            key = (entry.sid, int(entry.pid.split()[0][:-2]))
            if key in exact:
                raise ValueError("Duplicate raw reference")
            exact[key] = float(entry.RPS)
    if set(exact) != common:
        raise ValueError("Reference panels differ")
    by_round = []
    for i in range(12):
        errors = np.abs(
            [scores[k] - archived[k] for k in sorted(common) if k[1] == i + 1]
        )
        by_round.append(
            dict(
                period=i + 1,
                compared=len(errors),
                raw_max_abs=max(
                    abs(exact[k] - scores[k]) for k in common if k[1] == i + 1
                ),
                within_rounding=int((errors <= 0.000005000001).sum()),
                max_abs=float(errors.max()),
            )
        )
    return dict(
        submissions=len(scores),
        references=len(archived),
        matched=len(common),
        unpaired=len(set(archived) ^ set(scores)),
        active_unpaired=len(
            set(
                sub.loc[sub.IsActive == 1, ["Team", "period"]].itertuples(
                    index=False, name=None
                )
            )
            - common
        ),
        periods=by_round,
        archived_top_ten=[s for _, s in sorted(overall)[:10]],
    )


if __name__ == "__main__":
    print(json.dumps(reconcile(Path(sys.argv[1])), indent=2))
