"""Commit a checking-only allocation and replay it against the original control."""

from pathlib import Path
import json

import numpy as np
from ..arena.discovery import value
from ..arena.models import evaluate
from ..deep_eda.checks import interval
from ..deep_eda.encoding import relative_gain
from . import open_search, portfolio, stacking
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


RULES = ("vote", "stack", "reserved-stack")
LEGACY_VOTE = "4d00b43e88f258404d0200a551a679da9edfb4e0ab3441cfd3a547f433c802c3"


def allocate(d, card, bank, rule):
    if rule not in RULES:
        raise ValueError("Unknown combination rule")
    check = {k: x[: len(d.check)] for k, x in bank.items()}
    if rule == "vote":
        return dict(weights=portfolio.weights(d, card, check), draws=512)
    result = stacking.allocate(d, card, check, reserve=rule == "reserved-stack")
    return dict(**result, stacker=sha(stacking.__file__))


def freeze(root, data, expected, *, rule="vote"):
    if (root / "audit.json").exists():
        raise ValueError("Already scored. Use a fresh evaluation for the new rule")
    choice, d, bank = read(root, data, expected)
    alloc = allocate(d, choice["card"], bank, rule)
    return save(
        root / "allocation.json",
        dict(
            choice=expected,
            rule=rule,
            **alloc,
            selector=sha(Path(portfolio.__file__)),
            mix=sha(Path(__file__)),
        ),
    )


def audit(root, data, expected, entries=()):
    recipe = load(root / "allocation.json", expected)
    legacy = "rule" not in recipe and recipe["mix"] == LEGACY_VOTE
    if recipe["selector"] != sha(Path(portfolio.__file__)) or (
        not legacy and recipe["mix"] != sha(Path(__file__))
    ):
        raise ValueError("Allocation source changed")
    c, d, bank = read(root, data, recipe["choice"])
    n = len(d.check)
    rule = "vote" if legacy else recipe["rule"]
    actual = allocate(d, c["card"], bank, rule)
    w = actual["weights"]
    if any(recipe.get(k) != v for k, v in actual.items()):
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
    if not legacy:
        report["rule"] = rule
    f = root / "mix-audit.json"
    if f.exists():
        if f.read_bytes() != encode(report):
            raise ValueError("Changed mixture report")
    else:
        save(f, report)
    return report


def bind(cmds):
    t = cmds.add_parser("mix", help="Freeze a forecast mixture before opening scores")
    t.add_argument("step", choices=("freeze", "audit"))
    t.add_argument("root", type=Path)
    t.add_argument("data", type=Path)
    t.add_argument("--expect", required=True)
    t.add_argument(
        "--rule",
        choices=RULES,
        help="Freeze only. Reserve the second half for learning weights with reserved-stack.",
    )
    t.add_argument(
        "--entry",
        nargs=3,
        action="append",
        default=[],
        metavar=("NAME", "CODE", "PREDICTIONS"),
    )


def main(a):
    if a.step == "freeze":
        if a.entry:
            raise ValueError("Entries are already frozen in the parent choice")
        result = dict(receipt=freeze(a.root, a.data, a.expect, rule=a.rule or "vote"))
    else:
        if a.rule:
            raise ValueError("The combination rule is already frozen")
        result = audit(a.root, a.data, a.expect, a.entry)
    print(json.dumps(result, allow_nan=False, indent=2))
