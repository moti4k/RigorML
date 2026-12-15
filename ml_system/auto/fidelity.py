"""Check whether an early ranking can discard candidates without losing a valuable finalist."""

from collections import defaultdict
from hashlib import sha256
from decimal import Decimal
from functools import lru_cache
import json
from math import exp, fsum, lgamma, log, log1p
from pathlib import Path
import re

from .. import idea_memory as memory
from ..semantic_catalog import exclusion_keys
from . import seal

# The same recipes, metric, schedule, split design and resource pair must apply throughout.
SCOPE = {*memory.SCOPE, "design", "pilot_units", "target_units", "data_fraction"}
FIELDS = {
    "context",
    "scope",
    "pilot",
    "history",
    "margin",
    "max_miss",
    "protect",
    "looks",
    "confidence",
    "minimum_keep",
    "exclude",
    "panel",
    "blockers",
    "split_sha256",
}
HISTORY = {"family", "panel", "scope", "pilot", "final", "split_sha256"}


def _exact(value, fields):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError(f"Expected {sorted(fields)}")


def _unit(x):
    return memory.number(x) and 0 < x < 1


def _names(names):
    if not isinstance(names, list) or any(
        not isinstance(n, str) or not n.strip() for n in names
    ):
        raise ValueError("Expected a list of nonempty names")
    return names


def _score_map(scores, methods):
    _exact(scores, methods)
    if not all(memory.number(v) for v in scores.values()):
        raise ValueError("Complete finite scores are required, including poor recipes")


def _source(row):
    if (
        row["panel"] != "development"
        or not isinstance(row["split_sha256"], str)
        or not re.fullmatch("[a-f0-9]{64}", row["split_sha256"])
    ):
        raise ValueError("Supply paired development data with a split hash")


@lru_cache(maxsize=256)
def upper(misses, n, alpha):
    """Exact one-sided binomial upper limit. Invert P[X <= misses] in log space."""
    if not _unit(alpha) or not 0 <= misses <= n:
        raise ValueError("Invalid binomial count or tail probability")
    if misses == n:
        return 1.0
    if misses == 0:
        return 1.0 - alpha ** (1 / n)
    coefs = [
        lgamma(n + 1) - lgamma(j + 1) - lgamma(n - j + 1) for j in range(misses + 1)
    ]
    lo, hi = 0.0, 1.0
    for _ in range(52):
        p = (lo + hi) / 2
        a, b = log(p), log1p(-p)
        cdf = fsum(exp(c + j * a + (n - j) * b) for j, c in enumerate(coefs))
        if cdf > alpha:
            lo = p
        else:
            hi = p
    return hi


def survivors(scores, k, direction, protected=()):
    sign = 1 if direction == "min" else -1
    limit = sorted(sign * v for v in scores.values())[k - 1]
    return {m for m, x in scores.items() if sign * x <= limit} | set(protected)


def assess(spec):
    """Audit the pruning rule on complete prior curves, keeping the current endpoint hidden."""
    if not isinstance(spec, dict) or set(spec) - FIELDS:
        raise ValueError("Unknown screen fields. Never include a current final score.")
    _source(spec)
    ctx = spec["context"]
    matched = memory.context(ctx)
    if (
        set(ctx) - {*memory.SCOPE, "family", "traits"}
        or not isinstance(ctx.get("family"), str)
        or not exclusion_keys([ctx["family"]])
    ):
        raise ValueError("Provide a target family")
    scope = spec["scope"]
    _exact(scope, SCOPE)
    if (
        memory.context(scope) != matched
        or not isinstance(scope["design"], str)
        or not scope["design"].strip()
    ):
        raise ValueError("Name the same task and a versioned design")
    p, t = scope["pilot_units"], scope["target_units"]
    fraction = scope["data_fraction"]
    if (
        type(p) is not int
        or type(t) is not int
        or not 0 < p <= t
        or not memory.number(fraction)
        or not 0 < fraction <= 1
        or (p == t and fraction == 1)
    ):
        raise ValueError(
            "Specify a smaller number of training units or a smaller data fraction"
        )
    scores = spec["pilot"]
    if (
        not isinstance(scores, dict)
        or not 2 <= len(scores) <= 128
        or not all(memory.TOKEN.fullmatch(m) for m in scores)
    ):
        raise ValueError("Supply 2 to 128 distinct versioned method identifiers")
    methods = set(scores)
    _score_map(scores, methods)
    protected = spec.get("protect", {})
    if not isinstance(protected, dict) or set(protected) - methods:
        raise ValueError("Unknown protected method")
    _names(list(protected.values()))
    blockers = _names(spec.get("blockers", []))
    minimum = spec.get("minimum_keep", 1)
    confidence = spec.get("confidence", 0.95)
    margin, risk = spec["margin"], spec["max_miss"]
    looks = spec["looks"]
    if (
        not _unit(confidence)
        or not _unit(risk)
        or not memory.number(margin)
        or margin < 0
        or type(looks) is not int
        or not 1 <= looks <= 1000000
        or type(minimum) is not int
        or not 1 <= minimum <= len(methods)
    ):
        raise ValueError(
            "Check risk, confidence, absolute margin, planned looks and finalist count"
        )
    blocked = set(exclusion_keys([ctx["family"], *_names(spec.get("exclude", []))]))
    groups = defaultdict(list)
    # Each family contributes one observation. Check its worst split, pooling
    # seeds for identical splits upstream and merging intersecting known aliases.
    aliases_seen = {}
    excluded = 0
    identifiers = set()
    history = spec.get("history", [])
    if not isinstance(history, list):
        raise ValueError("History must be a list of paired races")
    for row in history:
        _exact(row, HISTORY)
        _source(row)
        aliases = exclusion_keys(_names([row["family"]]))
        if not aliases:
            raise ValueError("Empty historical family")
        if (
            row["scope"] != scope
            or blocked.intersection(aliases)
            or row["split_sha256"] == spec["split_sha256"]
        ):
            excluded += 1
            continue
        _score_map(row["pilot"], methods)
        _score_map(row["final"], methods)
        if row["split_sha256"] in identifiers:
            raise ValueError("Repeated split. Combine its seeds before calibration.")
        identifiers.add(row["split_sha256"])
        joint = set(aliases)
        for old in {aliases_seen[key] for key in aliases if key in aliases_seen}:
            joint.update(old)
        group = tuple(sorted(joint))
        for old in {aliases_seen[key] for key in aliases if key in aliases_seen} - {
            group
        }:
            groups[group].extend(groups.pop(old))
        for key in group:
            aliases_seen[key] = group
        groups[group].append(row)
    thresholds = []
    alpha = (1.0 - confidence) / ((len(methods) - minimum or 1) * looks)
    chosen = len(methods)
    direction = ctx["direction"]
    sign = 1 if direction == "min" else -1
    for k in range(minimum, len(methods)):
        failures = []
        for family, traces in sorted(groups.items()):
            for row in traces:
                # Do not let current protected exceptions make the historical rule look safer.
                subset = survivors(row["pilot"], k, direction)
                losses = {m: sign * Decimal(str(v)) for m, v in row["final"].items()}
                regret = min(losses[m] for m in subset) - min(losses.values())
                if regret > Decimal(str(margin)):
                    failures.append(family[0])
                    break
        bound = upper(len(failures), len(groups), alpha)
        thresholds.append(
            dict(keep=k, misses=len(failures), upper=bound, failed_families=failures)
        )
        if bound <= risk and not blockers:
            chosen = min(chosen, k)
    keep = survivors(scores, chosen, direction, protected)
    paused = sorted(methods - keep)
    reason = (
        "unrepresentative"
        if blockers
        else "no-history"
        if not groups
        else "risk-unresolved"
        if chosen == len(methods)
        else "ties-or-protection"
        if not paused
        else "supported"
    )
    return dict(
        schema=1,
        input_sha256=memory.fingerprint(spec),
        families=len(groups),
        excluded=excluded,
        panel="development",
        confidence=confidence,
        looks=looks,
        max_miss=risk,
        alpha_per_cutoff=alpha,
        keep_at_least=chosen,
        margin=margin,
        cutoffs=thresholds,
        reason=reason,
        protected=protected,
        blockers=blockers,
        advance=sorted(keep),
        pause=paused,
        next_step="pause-lower-ranked" if paused else "retain-and-reassess",
    )


def for_plan(plan, spec):
    if plan.get("history") == "blind" or plan.get("mode") == "manual":
        raise ValueError(
            "Historical screening is unavailable in blind or manually pinned campaigns"
        )
    if plan["context"] != spec["context"] or plan.get("exclude", []) != spec.get(
        "exclude", []
    ):
        raise ValueError("Screen must match the target and exclusions")
    ctx = plan["context"]
    jobs = plan["candidates"]
    by_method = defaultdict(list)
    for job in jobs:
        by_method[job["method"]].append(job)
    if any(
        len(by_method[m]) != 1
        or by_method[m][0].get("baseline", ctx["baseline"]) != ctx["baseline"]
        for m in spec["pilot"]
    ):
        raise ValueError(
            "Each screened method must map to one candidate with the same baseline"
        )
    report = assess(spec)
    parents = {j[k] for j in jobs for k in ("after_win", "after_pilot") if k in j}
    parents.update(k for path in plan.get("protected_paths", []) for k in path)
    preserved = [
        m
        for m in report["pause"]
        if by_method[m][0].get("required") or by_method[m][0]["id"] in parents
    ]
    report["pinned_by_plan"] = preserved
    report["defer_ids"] = sorted(
        by_method[m][0]["id"] for m in report["pause"] if m not in preserved
    )
    return report


def bind(cmds):
    p = cmds.add_parser("fidelity", help=__doc__)
    p.add_argument("spec", type=Path)
    p.add_argument("--save", type=Path)


def main(args):
    raw = args.spec.read_bytes()

    result = dict(assess(json.loads(raw)), receipt=sha256(raw).hexdigest())
    if args.save:
        seal.save(args.save, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
