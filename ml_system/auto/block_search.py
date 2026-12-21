"""Stress a selected result against a whole family of paired block contrasts."""

from hashlib import sha256
from itertools import product
import json
from math import fsum
from pathlib import Path
from random import Random

from .execution_audit import number, require, unique


def stress(data, draws=10000, seed=0):
    """Higher is better. All arms use the same additive unit and time blocks."""
    require(
        isinstance(data, dict) and set(data) == {"blocks", "baseline", "arms"},
        "Supply blocks, baseline and arms",
    )
    ids, baseline, arms = data["blocks"], data["baseline"], data["arms"]
    require(
        isinstance(ids, list)
        and all(type(k) is str and k.strip() for k in ids)
        and len(set(ids)) == len(ids),
        "Expected unique block identifiers",
    )
    require(
        isinstance(arms, dict)
        and arms
        and all(type(k) is str and k.strip() for k in arms),
        "Expected named alternatives",
    )
    require(
        type(draws) is int and 1 <= draws <= 1000000 and type(seed) is int,
        "Expected an integer seed and 1 to 1000000 draws",
    )
    for v in [baseline, *arms.values()]:
        require(
            isinstance(v, list)
            and len(v) == len(ids)
            and all(x is None or number(x) for x in v),
            "Invalid block series",
        )
    common = [
        j
        for j, x in enumerate(baseline)
        if x is not None and all(v[j] is not None for v in arms.values())
    ]
    n = len(common)
    require(n >= 2, "Need at least two common blocks")
    contrasts = {
        name: [v[j] - baseline[j] for j in common] for name, v in sorted(arms.items())
    }
    totals = {k: fsum(v) for k, v in contrasts.items()}
    winner = max(totals, key=totals.get)
    observed = totals[winner]
    winner_rows = contrasts[winner]
    exact = n <= 16 and (2**n) * n * len(arms) <= 20000000
    if exact:
        patterns = product((-1, 1), repeat=n)
    else:
        rng = Random(seed)
        patterns = (
            [1 if rng.getrandbits(1) else -1 for _ in range(n)] for _ in range(draws)
        )
    fixed = family = total = 0
    for signs in patterns:
        scores = {
            k: fsum(a * b for a, b in zip(v, signs, strict=True))
            for k, v in contrasts.items()
        }
        fixed += scores[winner] >= observed
        family += max(scores.values()) >= observed
        total += 1
    return dict(
        schema="block_search_v1",
        scheduled_blocks=len(ids),
        common_blocks=n,
        omitted_blocks=len(ids) - n,
        candidates=len(arms),
        selected=winner,
        observed_gain=observed,
        tied_for_best=sum(t == observed for t in totals.values()),
        beats_baseline=observed > 0,
        arm_gains=totals,
        worst_gain_after_one_block_removed=observed - max(winner_rows),
        positive_blocks=sum(x > 0 for x in winner_rows),
        patterns=total,
        exhaustive=exact,
        seed=None if exact else seed,
        fixed_exceedances=fixed,
        search_exceedances=family,
        fixed_fraction=fixed / total,
        search_fraction=family / total,
        independent_confirmation=False,
    )


def bind(cmds):
    p = cmds.add_parser("block-search", help=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)


def main(args):
    raw = args.file.read_bytes()
    report = stress(json.loads(raw, object_pairs_hook=unique), args.draws, args.seed)
    print(
        json.dumps(
            dict(report, input_sha256=sha256(raw).hexdigest()),
            indent=2,
            allow_nan=False,
        )
    )
