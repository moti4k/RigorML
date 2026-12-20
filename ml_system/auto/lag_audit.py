"""Measure how much a score-only delay misses when the training data arrive late."""

import json
from fractions import Fraction
from itertools import accumulate
from math import sqrt
from pathlib import Path
import re

from . import feedback, meter, panel_evidence


def _match(clean, late):
    for key in ("data_sha256", "code_sha256", "versions", "metric"):
        if not clean[key] or clean[key] != late[key]:
            raise ValueError(f"Different or absent {key}")
    if not all(
        re.fullmatch("[0-9a-f]{64}", clean[k]) for k in ("data_sha256", "code_sha256")
    ):
        raise ValueError("Provide data and training code digests")
    configs = []
    for pack in (clean, late):
        c = dict(pack["card"])
        c.pop("delay", None)
        c.pop("blend_delays", None)
        if c.get("task") != "series" or pack["metric"] != "rmse":
            raise ValueError("Require two RMSE time-series panels")
        configs.append(c)
    if configs[0] != configs[1] or clean["card"].get("delay", 0) != 0:
        raise ValueError("Start with an immediate fit and vary only label delay")
    for a, b in zip(clean["folds"], late["folds"], strict=True):
        if any(
            a[k] != b[k] for k in ("origin", "start_utc", "leads", "rows", "missing")
        ):
            raise ValueError("Different forecast origin or evaluation mask")
        h = a["rows"] + a["missing"]
        if (
            not a["start_utc"]
            or len(a["leads"]) != a["rows"]
            or any(type(i) is not int or not 1 <= i <= h for i in a["leads"])
            or sorted(set(a["leads"])) != a["leads"]
        ):
            raise ValueError("Invalid lead mask")


def _policies(report, panel, pilot, extra):
    result = feedback.replay(report, panel, pilot, [extra], detail=True)
    s = result["scenarios"][0]
    return s, {k: v["choices"] for k, v in s["rules"].items()}


def _difference(clean, late, first, second, width):
    counts = [f["rows"] for f in clean]
    n = sum(counts)

    def errors(folds, names):
        return [
            row["rows"] * Fraction(str(meter.number(row["scores"][name]))) ** 2
            for row, name in zip(folds, names, strict=True)
        ]

    a, b = errors(clean, first), errors(late, second)
    initial, delayed = sqrt(sum(a) / n), sqrt(sum(b) / n)

    # Exact prefix sums avoid cancellation when one week dominates the loss.
    # Compute all contiguous deletions in linear time.
    def retained(seq):
        sums = list(accumulate(seq, initial=0))
        return [
            sums[-1] - sums[i + width] + sums[i] for i in range(len(seq) - width + 1)
        ]

    removed = [
        sqrt(y / count) - sqrt(x / count)
        for x, y, count in zip(retained(a), retained(b), retained(counts), strict=True)
    ]
    return dict(
        score_only=initial,
        refit=delayed,
        change=delayed - initial,
        relative_percent=100 * (delayed / initial - 1) if initial else None,
        better=sum(x < y for x, y in zip(b, a, strict=True)),
        worse=sum(x > y for x, y in zip(b, a, strict=True)),
        omission_change=[min(removed), max(removed)],
    )


def compare(clean, late, names, pilot, width, *, projection=False):
    """Changes are descriptive and evaluated on the same ordered development rows."""
    if any(k == "past_blend" or k.startswith("blend_") for k in names):
        raise ValueError(
            "Use base forecasts in the panel. Compare adaptive blends separately."
        )
    _match(clean, late)
    wait = feedback._clock(late["card"], late["folds"])
    if (
        type(width) is not int
        or type(pilot) is not int
        or not 1 <= width < len(clean["folds"]) - pilot
    ):
        raise ValueError("Omit fewer blocks than the evaluation span")
    n = len(clean["folds"]) - pilot
    prior, proxy = _policies(clean, names, pilot, wait)
    actual, refit = _policies(late, names, pilot, 0)
    if actual["initially_resolved"] != prior["initially_resolved"]:
        raise ValueError("Incompatible feedback clocks")
    for group, lag, report in ((proxy, wait, clean), (refit, 0, late)):
        group["half"] = ["linear_mean"] * n
        if projection:
            for rule in ("pooled", "pooled_clip"):
                group[rule] = [f"blend_{rule}_lag{lag}"] * n
        checks = sorted(set(names) | {v[0] for v in group.values()})
        panel_evidence.development(report, checks)
    right, left = late["folds"][pilot:], clean["folds"][pilot:]
    result = {}
    for key in proxy:
        a, b = proxy[key], refit[key]
        item = _difference(left, right, a, b, width)
        if key in prior["rules"]:
            # Evaluate the old decisions on refitted scores for decomposition
            # only. An unavailable clean history must never drive deployment.
            held = _difference(left, right, a, a, width)["refit"]
            item.update(
                refit_at_proxy_choices=held,
                refit_component=held - item["score_only"],
                choice_component=item["refit"] - held,
                changed_choices=sum(i != j for i, j in zip(a, b, strict=True)),
                switches=[s["rules"][key]["switches"] for s in (prior, actual)],
            )
        result[key] = item
    return dict(
        scope="Development only. Positive change means higher RMSE under actual delay. Components depend on decomposition order.",
        delay_ticks=late["card"].get("delay", 0),
        score_wait_blocks=wait,
        initially_resolved=actual["initially_resolved"],
        pilot=pilot,
        methods=names,
        rows=sum(f["rows"] for f in right),
        missing=sum(f["missing"] for f in right),
        deleted_blocks=width,
        initial=[prior["initial"], actual["initial"]],
        policies=result,
    )


def bind(cmds):
    p = cmds.add_parser("delay-audit", help=__doc__)
    p.add_argument("immediate", type=Path)
    p.add_argument("delayed", type=Path)
    p.add_argument("--panel", nargs="+", required=True)
    p.add_argument("--pilot", type=int, required=True)
    p.add_argument("--omit", type=int, default=1)
    p.add_argument("--projection", action="store_true")


def main(args):
    a, b = (json.loads(p.read_bytes()) for p in (args.immediate, args.delayed))
    report = compare(
        a, b, args.panel, args.pilot, args.omit, projection=args.projection
    )
    print(
        json.dumps(
            dict(inputs=[meter.digest(a), meter.digest(b)], **report),
            indent=2,
            allow_nan=False,
        )
    )
