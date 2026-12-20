"""Identify a second finalist that covers the pilot leader's historical failures."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import fsum, isfinite
from pathlib import Path
from statistics import fmean
import json

from . import horizon, seal
from .fidelity import _exact, _names, _source
from .. import idea_memory as memory
from ..semantic_catalog import exclusion_keys


def ranks(values):
    """Normalized midranks. Equal scores must not acquire an arbitrary advantage."""
    order = sorted(values.values())
    return {
        k: (bisect_left(order, v) + bisect_right(order, v) - 1) / (2 * (len(order) - 1))
        for k, v in values.items()
    }


def _shape(scores):
    before, now = (ranks({k: v[i] for k, v in scores.items()}) for i in (0, 1))
    return {k: (now[k], before[k] - now[k]) for k in sorted(now)}


def _distance(current, previous):
    return fmean(
        abs(current[k][0] - previous[k][0]) + abs(current[k][1] - previous[k][1])
        for k in current
    )


def _admitted(pilot, archive):
    # Exclude before fitting or returning any provenance hash based on scores.
    _exact(archive, {"scope", "races"})
    if not isinstance(archive["races"], list):
        raise ValueError("Expected historical races")
    blocked = horizon._aliases(pilot["family"]) | set(
        exclusion_keys(_names(pilot["exclude"]))
    )
    rows = []
    for row in archive["races"]:
        _exact(row, horizon.FIELDS)
        _source(row)
        if (
            row["split_sha256"] != pilot["split_sha256"]
            and not horizon._aliases(row["family"]) & blocked
        ):
            rows.append(row)
    allowed = dict(scope=archive["scope"], races=rows)
    # Share the pinned horizon validator for clocks, duplicate trials, scope and
    # the complete method set. Its individual ranking is an extra comparator.
    forecast = horizon.estimate(pilot, allowed)
    if forecast["excluded"]:
        raise ValueError("History filters disagree")
    return rows, forecast


def _costs(budget, names, leader):
    if budget is None:
        return {k: None for k in names if k != leader}
    _exact(budget, {"remaining_seconds", "reserve_seconds", "finish_seconds"})
    finish = budget["finish_seconds"]
    _exact(finish, names)
    left, reserve = budget["remaining_seconds"], budget["reserve_seconds"]
    if (
        not all(memory.number(v) and v > 0 for v in [left, reserve, *finish.values()])
        or reserve >= left
    ):
        raise ValueError("Supply positive remaining costs and a delivery reserve")
    return {
        k: finish[leader] + finish[k]
        for k in names
        if k != leader and finish[leader] + finish[k] <= left - reserve
    }


def recommend(pilot, archive, budget=None):
    """Advisory only. Estimate the regret of the better member of a completed pair."""
    rows, forecast = _admitted(pilot, archive)
    if pilot["scope"]["direction"] != "min" or any(
        x <= 0
        for row in [pilot, *rows]
        for curve in row["scores"].values()
        for x in curve
    ):
        raise ValueError(
            "Relative regret requires a strictly positive loss to minimize"
        )
    methods = sorted(pilot["scores"], key=lambda k: (pilot["scores"][k][1], k))
    leader = methods[0]
    costs = _costs(budget, methods, leader)
    base = dict(
        schema=1,
        mode="shadow",
        leader=leader,
        pilot_sha256=forecast["pilot_sha256"],
        matched_sha256=forecast["history_sha256"],
        budget_sha256=memory.fingerprint(budget) if budget is not None else None,
        target=forecast["target"],
        excluded=len(archive["races"]) - len(rows),
        families=forecast["families"],
        eligible=list(costs),
        scope="Development only. Terminal loss, one vote per historical family. Keep the saved incumbent. No pruning or job launch.",
    )
    if not costs or forecast["families"] < 5:
        return dict(
            base,
            pair=[],
            reason="no-pair-fits" if not costs else "insufficient-history",
        )
    current = _shape(pilot["scores"])
    groups = defaultdict(list)
    for row in rows:
        end = {k: v[-1] for k, v in row["scores"].items()}
        best = min(end.values())
        delta = {k: min(end[k], end[leader]) / best - 1 for k in costs}
        if not all(isfinite(d) and d <= 1e100 for d in delta.values()):
            raise ValueError("Endpoint loss ratios are unstable")
        raw = {k: min(end[k], end[leader]) - best for k in costs}
        groups[row["family"]].append(
            (_distance(current, _shape(row["scores"])), delta, raw)
        )

    votes = {}
    for family, obs in sorted(groups.items()):
        distance = fmean(d for d, _, _ in obs)
        votes[family] = (
            1 / (1 + distance),
            {k: fmean(changes[k] for _, changes, _ in obs) for k in costs},
        )
    mass = fsum(w for w, _ in votes.values())
    rivals = {}
    for k in costs:
        values = [changes[k] for _, changes in votes.values()]
        rivals[k] = dict(
            pair_seconds=costs[k],
            regret=fsum(w * d[k] for w, d in votes.values()) / mass,
            unweighted=fmean(values),
            worst_family=max(values),
        )
    pick = min(costs, key=lambda k: (rivals[k]["regret"], k))
    runner = next(k for k in methods if k in costs)
    differences = {family: v[pick] - v[runner] for family, (_, v) in votes.items()}
    # Report how much the historical argument depends on a single family or
    # a tiny denominator. These are diagnostics, never target endpoint data.
    raw_change = fmean(
        fmean(raw[pick] - raw[runner] for _, _, raw in obs) for obs in groups.values()
    )
    weighted_changes = {k: votes[k][0] * d for k, d in differences.items()}
    total = fsum(weighted_changes.values())
    omissions = [
        (total - w) / (mass - votes[k][0]) for k, w in weighted_changes.items()
    ]
    flags = []
    if raw_change > 0:
        flags.append("raw-loss-higher")
    if max(omissions) > 0:
        flags.append("one-family-can-reverse")
    return dict(
        base,
        pair=[leader, pick],
        cautions=flags,
        next_check="Keep the score runner-up as an explicit control. Compare on matched later development blocks before adopting any allocation rule.",
        reason="paired-history",
        next_by_score=runner,
        next_by_single_forecast=next(k for k in forecast["order"] if k in costs),
        next_without_similarity=min(costs, key=lambda k: (rivals[k]["unweighted"], k)),
        candidates=rivals,
        history_vs_runner_up=dict(
            better=sum(d < 0 for d in differences.values()),
            same=sum(d == 0 for d in differences.values()),
            worse=sum(d > 0 for d in differences.values()),
            largest_harm=max(0.0, max(differences.values())),
            change_in_mean_loss=raw_change,
            leave_one_family_out=[min(omissions), max(omissions)],
        ),
    )


def bind(cmds):
    p = cmds.add_parser("challenger", help=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--expect", required=True, help="Pinned history SHA256")
    p.add_argument(
        "--budget", type=Path, help="Remaining time, reserve and finish costs"
    )
    p.add_argument("--save", type=Path)


def main(args):
    result = recommend(
        json.loads(args.pilot.read_bytes()),
        seal.load(args.history, args.expect),
        json.loads(args.budget.read_bytes()) if args.budget else None,
    )
    if args.save:
        seal.save(args.save, result)
    print(json.dumps(result, indent=2, allow_nan=False))
