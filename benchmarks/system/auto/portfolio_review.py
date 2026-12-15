"""Recompute the display from each recorded split. Standard library only."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

RESULT = "58bb898b8d40c1938bd7aa300c6bfb42760694dbc8a1babcc39f5ed1824bc8e7"


def comparison():
    b = Path(__file__).with_name("transfer.json").read_bytes()
    if sha256(b).hexdigest() != RESULT:
        raise ValueError("Unexpected selection panel")
    study = json.loads(b)
    rows = []
    for name, scores in study["means"].items():
        parts = [r for r in study["results"] if r["name"] == name]
        if len(parts) != 3 or {p["seed"] for p in parts} != {81, 415, 903}:
            raise ValueError("Incomplete panel")
        for key, val in scores.items():
            if abs(mean(p["scores"][key] for p in parts) - val) > 1e-10:
                raise ValueError("Invalid reported loss")
        rows.append(dict(name=name, metric=parts[0]["metric"], scores=scores))
    return rows
