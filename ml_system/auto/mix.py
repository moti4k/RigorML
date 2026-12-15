"""Commit a checking-only allocation and replay it against the original control."""

from pathlib import Path
import json

import numpy as np
from ..arena.discovery import value
from ..arena.models import evaluate
from ..deep_eda.checks import interval
from ..deep_eda.encoding import relative_gain
from . import open_search, portfolio
from .seal import encode, load, save, sha


def read(root, data, expected):
    choice = load(root / "choice.json", expected)
    path = root / "predictions.npz"
    if (
        choice["source"] != open_search.sources()
        or choice["data"] != sha(data)
        or choice["forecasts"] != sha(path)
    ):
        raise ValueError("Forecasts, input or implementation changed")
    d = open_search.design(data, choice["card"])
    with np.load(path, allow_pickle=False) as outputs:
        bank = {k: outputs[k] for k in outputs}
    return choice, d, bank


def freeze(root, data, expected):
    if (root / "audit.json").exists():
        raise ValueError("Already scored. Use a fresh evaluation for the new rule")
    choice, d, bank = read(root, data, expected)
    alloc = portfolio.weights(d, choice["card"], {k: x[: len(d.check)] for k, x in bank.items()})
    return save(
        root / "allocation.json",
        dict(
            choice=expected,
            weights=alloc,
            selector=sha(Path(portfolio.__file__)),
            mix=sha(Path(__file__)),
            draws=512,
        ),
    )


def audit(root, data, expected, entries=()):
    recipe = load(root / "allocation.json", expected)
    if recipe["selector"] != sha(Path(portfolio.__file__)) or recipe["mix"] != sha(Path(__file__)):
        raise ValueError("Allocation source changed")
    c, d, bank = read(root, data, recipe["choice"])
    n = len(d.check)
    w = portfolio.weights(d, c["card"], {k: x[:n] for k, x in bank.items()})
    if w != recipe["weights"]:
        raise ValueError("Allocation does not replay")
    primary = open_search.audit(root, data, recipe["choice"], entries)
    domain = c["card"]["domain"]
    pred = portfolio.blend({k: x[n:] for k, x in bank.items()}, w)
    old = evaluate(d, domain, d.audit, bank[c["control"]][n:])
    new = evaluate(d, domain, d.audit, pred)
    report = dict(
        receipt=expected,
        metric=primary["metric"],
        weights=w,
        control=c["control"],
        control_score=value(d, domain, old),
        score=value(d, domain, new),
        gain=relative_gain(d, old, new),
        paired=interval(d, old, new),
        external=primary["external"],
    )
    f = root / "mix-audit.json"
    if f.exists():
        if f.read_bytes() != encode(report):
            raise ValueError("Changed mixture report")
    else:
        save(f, report)
    return report


def bind(cmds):
    t = cmds.add_parser("mix", help="Freeze a resampled forecast mixture before opening scores")
    t.add_argument("step", choices=("freeze", "audit"))
    t.add_argument("root", type=Path)
    t.add_argument("data", type=Path)
    t.add_argument("--expect", required=True)
    t.add_argument("--entry", nargs=3, action="append", default=[], metavar=("NAME", "CODE", "PREDICTIONS"))


def main(a):
    if a.step == "freeze":
        if a.entry:
            raise ValueError("Entries are already frozen in the parent choice")
        result = dict(receipt=freeze(a.root, a.data, a.expect))
    else:
        result = audit(a.root, a.data, a.expect, a.entry)
    print(json.dumps(result, allow_nan=False, indent=2))
