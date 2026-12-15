"""Audit the archived choice, or refit the reviewed methods on a dedicated Linux worker."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from . import design as D

ROOT = Path(__file__).parent


def read(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def verify():
    authors, choice, audit = map(read, ("authors", "freeze", "audit"))
    key = hashlib.sha256((ROOT / "registry.json").read_bytes()).hexdigest()
    if authors["registry"] != key or choice["registry"] != key:
        raise ValueError("Mismatched policy")
    expected = set(read("registry")["prompts"]) | {"refine", "reframe"}
    if set(authors["costs"]) != expected:
        raise ValueError("Missing author")
    check = choice["check"]
    for rows, n in ((check, 105), (audit, 72)):
        if set(rows) != expected:
            raise ValueError("Incomplete panel")
        for arm, r in rows.items():
            code = hashlib.sha256((ROOT / (arm + ".txt")).read_bytes()).hexdigest()
            if code != r["source"] or code != authors["costs"][arm]["code"]:
                raise ValueError("Changed source")
            if any(r[k]["n"] != n for k in D.DIGESTS) or not np.isclose(
                r["mean"],
                np.mean([r[k]["score"] for k in D.DIGESTS]),
                atol=1e-12,
                rtol=0,
            ):
                raise ValueError("Invalid reported panel")
    winner = min(check, key=lambda k: check[k]["mean"])
    if winner != choice["selected"]:
        raise ValueError("Development winner changed")
    return dict(
        selected=winner,
        losses={
            k: dict(
                development=v["mean"],
                later=audit[k]["mean"],
                change={
                    s: audit[k][s]["score"] - audit["independent"][s]["score"]
                    for s in D.DIGESTS
                },
            )
            for k, v in check.items()
        },
    )


def refit(folder, cut):
    from ..roles.runner import run

    raw = D.data(folder)
    for arm in read("authors")["costs"]:
        source = (ROOT / (arm + ".txt")).read_text()
        expected = (read("freeze")["check"] if cut == "2023" else read("audit"))[arm]
        for asset in D.DIGESTS:
            x, y, days = D.windows(raw, asset)
            fit = days < cut
            test = (~fit) & (days < ("2025" if cut == "2023" else "2027"))
            row = run(asset, (x[fit], y[fit], x[test]), source)
            p = np.asarray(row["prediction"])
            if p.shape != y[test].shape or not np.isfinite(p).all():
                raise ValueError("Invalid forecasts")
            score = float(np.mean((p - y[test]) ** 2) ** 0.5)
            if not np.isclose(score, expected[asset]["score"], atol=1e-8, rtol=0):
                raise ValueError((arm, asset, score))
            print(
                cut,
                arm,
                asset,
                score,
                hashlib.sha256(p.tobytes()).hexdigest() == expected[asset]["hash"],
                flush=True,
            )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
    if len(sys.argv) > 1:
        for cut in ["2023", "2025"]:
            refit(Path(sys.argv[1]), cut)
