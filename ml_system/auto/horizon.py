"""Estimate the value of continuing a pilot. Shadow ranking only, with no pruning."""

from collections import defaultdict
from math import isfinite, sqrt
from statistics import fmean
from pathlib import Path
import json

from .. import idea_memory as memory
from ..semantic_catalog import exclusion_keys
from . import seal
from .fidelity import _exact, _names, _source

FIELDS = {"family", "split_sha256", "seed", "panel", "unit", "scores"}


def _scope(scope):
    _exact(scope, {*memory.SCOPE, "design", "stages", "margin"})
    memory.context(scope)
    stages = scope["stages"]
    if (
        not isinstance(scope["design"], str)
        or not scope["design"].strip()
        or not isinstance(stages, list)
        or len(stages) < 3
        or any(type(n) is not int or n < 1 for n in stages)
        or stages != sorted(set(stages))
        or not memory.number(scope["margin"])
        or scope["margin"] < 0
    ):
        raise ValueError(
            "Specify a versioned design, increasing stages and a nonnegative normalized margin"
        )


def _trace(row, methods, length, sign):
    _source(row)
    if (
        type(row["seed"]) is not int
        or not memory.number(row["unit"])
        or row["unit"] <= 0
    ):
        raise ValueError("Require an integer seed and a positive metric unit")
    _exact(row["scores"], methods)
    values = {}
    for method, series in row["scores"].items():
        if (
            not isinstance(series, list)
            or len(series) != length
            or not all(memory.number(v) for v in series)
        ):
            raise ValueError(
                "Require two current checkpoints and complete historical trajectories"
            )
        values[method] = [sign * v / row["unit"] for v in series]
        if not all(isfinite(x) and abs(x) < 1e100 for x in values[method]):
            raise ValueError("Check normalized scores")
    incumbent = min(min(v[:2]) for v in values.values())
    return {
        k: (
            (x[1], x[0] - x[1], x[1] - incumbent),
            max(0.0, incumbent - min(x[2:])) if length > 2 else None,
        )
        for k, x in values.items()
    }


def _aliases(family):
    keys = exclusion_keys(_names([family]))
    if not keys:
        raise ValueError("Provide a family identifier")
    return set(keys)


def _mean(values):
    return tuple(fmean(xs) for xs in zip(*values, strict=True))


def estimate(pilot, archive):
    """Treat a family as one observation, even if it has several seeds or folds."""
    _exact(pilot, FIELDS | {"scope", "seconds", "exclude"})
    _exact(archive, {"scope", "races"})
    scope = pilot["scope"]
    _scope(scope)
    _scope(archive["scope"])
    if memory.fingerprint(archive["scope"]) != memory.fingerprint(scope):
        raise ValueError("Different curve designs or tasks")
    if not isinstance(archive["races"], list):
        raise ValueError("Expected historical races")
    methods = pilot["scores"]
    if (
        not isinstance(methods, dict)
        or not 2 <= len(methods) <= 128
        or not all(isinstance(m, str) and memory.TOKEN.fullmatch(m) for m in methods)
    ):
        raise ValueError("Provide a menu of 2 to 128 distinct methods")
    _exact(pilot["seconds"], methods)
    if not all(memory.number(v) and v > 0 for v in pilot["seconds"].values()):
        raise ValueError("Expected positive prefix seconds for every recipe")
    direction = 1 if scope["direction"] == "min" else -1
    current = _trace(pilot, methods, 2, direction)
    excluded = _aliases(pilot["family"]) | set(exclusion_keys(_names(pilot["exclude"])))
    grouped = defaultdict(list)
    identities = set()
    by_alias = {}
    owner = {}
    skipped = 0
    for row in archive["races"]:
        _exact(row, FIELDS)
        _source(row)
        keys = _aliases(row["family"])
        digest = row["split_sha256"]
        if excluded & keys or digest == pilot["split_sha256"]:
            skipped += 1
            continue
        obs = _trace(row, methods, len(scope["stages"]), direction)
        # Reject ambiguous labels instead of silently turning related data into independent votes.
        name = row["family"]
        if (
            any(by_alias.setdefault(k, name) != name for k in keys)
            or owner.setdefault(digest, name) != name
        ):
            raise ValueError(
                "Consolidate aliases and repeated splits under a single family name"
            )
        key = (digest, row["seed"])
        if key in identities:
            raise ValueError("Repeated historical split and seed")
        identities.add(key)
        grouped[name].append(obs)

    base = dict(
        schema=1,
        mode="shadow",
        families=len(grouped),
        excluded=skipped,
        pilot_sha256=memory.fingerprint(pilot),
        history_sha256=memory.fingerprint(archive),
        target=scope["stages"][-1],
        margin=scope["margin"],
    )
    if len(grouped) < 5:
        return dict(base, reason="insufficient-families", order=[], forecasts={})
    forecasts = {}
    for m in sorted(methods):
        here = current[m][0]
        races = []
        for name, rows in sorted(grouped.items()):
            # Distance is to the family, not to its best seed.
            def describe(obs):
                vector, gain = obs[m]
                distance = sum(abs(a - b) for a, b in zip(here, vector, strict=True))
                return distance, float(gain > scope["margin"]), gain

            distance, p, g = _mean(describe(obs) for obs in rows)
            races.append((distance, name, p, g))
        races.sort()
        near = races[:5]
        prior, average = _mean(row[2:] for row in races)
        local, gain = _mean(row[2:] for row in near)
        expected = (average + gain) * 0.5
        forecasts[m] = dict(
            historical_rate=prior,
            estimated_rate=0.5 * (prior + local),
            expected_gain=expected,
            priority=expected / sqrt(pilot["seconds"][m]),
            neighbors=[dict(family=name, distance=d) for d, name, _, _ in near],
        )
    order = sorted(methods, key=lambda k: (-forecasts[k]["priority"], k))
    return dict(base, reason="historical-projection", order=order, forecasts=forecasts)


def bind(cmds):
    p = cmds.add_parser("horizon", help=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--expect", required=True, help="SHA256 of historical input")
    p.add_argument("--save", type=Path)


def main(args):
    result = estimate(
        json.loads(args.pilot.read_bytes()), seal.load(args.history, args.expect)
    )
    if args.save:
        seal.save(args.save, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
