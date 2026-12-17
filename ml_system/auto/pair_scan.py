"""Fit-only product discovery under an exchangeable global null."""

import csv
import json
from pathlib import Path
import numpy as np


def screen(x, y, *, iid=False, repeats=199, seed=75):
    """Test independence of all labels from the design, including the pair search."""
    if not iid:
        raise ValueError(
            "Requires exchangeable rows. Do not shuffle series or grouped data."
        )
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] < 2
        or len(x) < 4
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.ptp(y) == 0
        or not isinstance(repeats, int)
        or repeats < 19
    ):
        raise ValueError("Need finite X, varying y and at least 19 permutations")
    d = x.shape[1]
    if len(x) * (d * (d - 1) // 2 + repeats + 1) > 10_000_000 or repeats > 9999:
        raise ValueError(
            "Use a smaller prespecified discovery panel or fewer permutations"
        )
    left, right = np.triu_indices(d, 1)
    z = x - x.mean(axis=0)
    products = z[:, left] * z[:, right]
    products -= products.mean(axis=0)
    norms = np.linalg.norm(products, axis=0)
    if not np.any(norms > 0) or not np.isfinite(norms).all():
        raise ValueError("No valid products")
    products /= np.where(norms > 0, norms, 1)
    target = y - y.mean()
    target /= np.linalg.norm(target)
    rng = np.random.default_rng(seed)
    peak = naive = 0
    for start in range(0, repeats + 1, 64):
        batch = np.stack(
            [
                target if i == 0 else rng.permutation(target)
                for i in range(start, min(start + 64, repeats + 1))
            ]
        )
        values = np.abs(batch @ products)
        if not np.isfinite(values).all():
            raise ValueError("Rescale the panel")
        if start == 0:
            best = int(values[0].argmax())
            observed = values[0, best]
        cutoff = observed - 1e-13
        peak += int((values.max(axis=1) >= cutoff).sum())
        naive += int((values[:, best] >= cutoff).sum())
    return dict(
        pair=[int(left[best]), int(right[best])],
        candidates=len(left),
        abs_correlation=float(observed),
        max_p=peak / (repeats + 1),
        unadjusted_selected_p=naive / (repeats + 1),
        permutations=repeats,
        seed=seed,
        scope="Global IID independence only. Confirm incremental value on untouched units.",
    )


def bind(cmds):
    p = cmds.add_parser(
        "pair-scan", help="Screen products under the global independence null"
    )
    p.add_argument("csv", type=Path)
    p.add_argument("--target", required=True)
    p.add_argument("--features", nargs="+", required=True)
    p.add_argument(
        "--iid",
        action="store_true",
        required=True,
        help="Affirm exchangeable rows under the null",
    )
    p.add_argument("--repeats", type=int, default=199)


def main(a):
    keys = [a.target, *a.features]
    with a.csv.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if len(set(keys)) != len(keys) or any(
            (reader.fieldnames or []).count(k) != 1 for k in keys
        ):
            raise ValueError("Use distinct unique columns")
        rows = list(reader)
    if any(None in r or any(not (r[k] or "").strip() for k in keys) for r in rows):
        raise ValueError("Missing or malformed CSV row")
    out = screen(
        [[r[k] for k in a.features] for r in rows],
        [r[a.target] for r in rows],
        iid=a.iid,
        repeats=a.repeats,
    )
    out["features"] = [a.features[i] for i in out["pair"]]
    print(json.dumps(out, indent=2, allow_nan=False))
