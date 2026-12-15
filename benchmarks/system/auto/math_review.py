"""Audit the published decision ledger and paired arithmetic without fetching data."""

from hashlib import sha256
import json
from pathlib import Path
import math

from ml_system.auto.seal import encode
from .math_trial import ARMS, SEEDS, pick, summarize

HERE = Path(__file__).parent
LOCK = "f197be26838929983cf58cbe2803372759e40fc31b7e128c6a3a3ab1548344f0"


def review(panel):
    tasks = json.loads((HERE / "pmlb.json").read_bytes())
    rows = panel["results"]
    keys = {(r["name"], r["seed"], r["arm"]) for r in rows}
    if len(keys) != len(rows) or keys != {(x, s, a) for x in tasks for s in SEEDS for a in ARMS}:
        raise ValueError("Check coverage and duplicates")
    original = [{k: v for k, v in row.items() if k not in ("control", "results")} for row in rows]
    if (
        panel["receipt"] != LOCK
        or sha256(encode(dict(**panel["registration"], rows=original))).hexdigest() != LOCK
    ):
        raise ValueError("Development record changed")
    for row in rows:
        if set(row["results"]) != set(row["choices"]):
            raise ValueError("Missing or additional rule")
        for rule, index in row["choices"].items():
            candidate = row["results"][rule]
            if index != pick(row["development"], rule) or candidate["changed"] != (index is not None):
                raise ValueError("Different selection")
            if index is None and candidate["score"] != row["control"]:
                raise ValueError("Changed fallback")
            if not math.isclose(1 - candidate["score"] / row["control"], candidate["gain"], abs_tol=1e-12):
                raise ValueError("Different paired gain")
    scores = summarize(rows)
    if panel["summary"] != scores:
        raise ValueError("Different summary")
    return scores


if __name__ == "__main__":
    print(json.dumps(review(json.loads((HERE / "math-panel.json").read_bytes())), indent=2))
