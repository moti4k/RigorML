"""Secondary replay on three previously inspected development series."""

import json

from ml_system.auto.panel_evidence import pilot_replay
from .score import read


def replay():
    remaining = read("remaining.json")
    results = {}
    for key, case in read("design.json")["packet"]["cases"].items():
        rows = case["shown"] + remaining[key]
        if len(rows) == 64:
            methods = case["ABCD"]
            folds = [
                dict(rows=n, scores=dict(zip(methods, values, strict=True)))
                for n, *values in rows
            ]
            results[key] = pilot_replay(case["metric"], methods, folds, [8, 16, 32])
    return results


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
