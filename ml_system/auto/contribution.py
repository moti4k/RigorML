"""Refit a frozen stack without each distinct contributor before opening the audit."""

import json
from pathlib import Path
import numpy as np

from . import mix, portfolio, stacking
from .seal import encode, load, save, sha
from ..arena.discovery import value
from ..arena.models import evaluate
from ..deep_eda.checks import interval


def reductions(d, card, bank, reserve):
    """Use only the checking forecasts available to the original stacker."""
    keep = stacking.partition(d)[1] if reserve else np.arange(len(d.check))
    groups = []
    for name in sorted(bank):
        for group in groups:
            if np.array_equal(bank[name][keep], bank[group[0]][keep]):
                group.append(name)
                break
        else:
            groups.append([name])
    if len(groups) < 2:
        raise ValueError(
            "Need at least two distinct contributors on the weight-fitting rows"
        )
    cases = []
    for group in groups:
        rest = {k: v for k, v in bank.items() if k not in group}
        result = stacking.allocate(d, card, rest, reserve=reserve)
        cases.append(dict(removed=group, **result))
    return cases


def prepare(root, data, expected):
    recipe = load(root / "allocation.json", expected)
    rule = recipe.get("rule")
    if rule not in ("stack", "reserved-stack"):
        raise ValueError("Requires a pre-audit stack or reserved-stack allocation")
    choice, d, bank = mix.read(root, data, recipe["choice"])
    actual = mix.allocate(d, choice["card"], bank, rule)
    if (
        recipe["mix"] != sha(mix.__file__)
        or recipe["selector"] != sha(portfolio.__file__)
        or any(recipe.get(k) != v for k, v in actual.items())
    ):
        raise ValueError("Original allocation no longer reproduces")
    check = {k: v[: len(d.check)] for k, v in bank.items()}
    cases = reductions(d, choice["card"], check, rule == "reserved-stack")
    plan = dict(allocation=expected, source=sha(__file__), cases=cases)
    return plan, choice, d, bank


def freeze(root, data, expected):
    if any(
        (root / name).exists()
        for name in ("audit.json", "mix-audit.json", "contribution-audit.json")
    ):
        raise ValueError("Scores already open. Use a fresh evaluation.")
    plan, *_ = prepare(root, data, expected)
    return save(root / "contribution.json", plan)


def audit(root, data, expected, entries=()):
    plan = load(root / "contribution.json", expected)
    replay, choice, d, bank = prepare(root, data, plan["allocation"])
    if plan != replay:
        raise ValueError("Reduced allocations changed")
    result = mix.audit(root, data, plan["allocation"], entries)
    held = {k: v[len(d.check) :] for k, v in bank.items()}
    domain = choice["card"]["domain"]

    def losses(weights):
        return evaluate(d, domain, d.audit, portfolio.blend(held, weights))

    full = losses(result["weights"])
    cases = []
    for case in plan["cases"]:
        reduced = losses(case["weights"])
        score = value(d, domain, reduced)
        cases.append(
            dict(
                removed=case["removed"],
                weight=sum(result["weights"].get(n, 0.0) for n in case["removed"]),
                without=score,
                loss_increase=score - result["score"],
                paired=interval(d, reduced, full),
            )
        )
    report = dict(
        receipt=expected,
        metric=result["metric"],
        full=result["score"],
        control=result["control_score"],
        scope="Exploratory paired intervals per removal. Confirm any pruning on fresh data.",
        cases=cases,
    )
    path = root / "contribution-audit.json"
    if path.exists():
        if path.read_bytes() != encode(report):
            raise ValueError("Changed contribution report")
    else:
        save(path, report)
    return report


def bind(cmds):
    t = cmds.add_parser(
        "contribution",
        help="Refit a stack without each contributor and measure held loss",
    )
    t.add_argument("step", choices=("freeze", "audit"))
    t.add_argument("root", type=Path)
    t.add_argument("data", type=Path)
    t.add_argument("--expect", required=True)
    t.add_argument(
        "--entry",
        nargs=3,
        action="append",
        default=[],
        metavar=("NAME", "CODE", "PREDICTIONS"),
    )


def main(args):
    if args.step == "freeze":
        if args.entry:
            raise ValueError("Use the existing allocation receipt only")
        report = dict(receipt=freeze(args.root, args.data, args.expect))
    else:
        report = audit(args.root, args.data, args.expect, args.entry)
    print(json.dumps(report, indent=2, allow_nan=False))
