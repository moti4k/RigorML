"""Read-only analysis. No validation or audit score enters the admission policy."""

import hashlib
import json
import math
from statistics import median


def summarize(row, result, audit):
    """Match only the same data, label, split, role assignment and evaluation implementation."""
    seal = dict(
        dataset=row["dataset"],
        contract=row["config"]["contract"],
        domain=row["config"]["domain"],
        layout=row["layout"],
        source=row["source"],
    )
    identity = hashlib.sha256(json.dumps(seal, sort_keys=True).encode()).hexdigest()[:24]
    direction = 1 if audit["metric"] in ("accuracy", "ndcg10") else -1
    score = result["audit"]
    gain = direction * (score["selected"] - score["strong"])
    interval = result.get("interval")
    verdict = "uncertain"
    if interval:
        verdict = "positive" if interval[0] > 0 else "negative" if interval[1] < 0 else "uncertain"
    if not audit.get("changed_predictions", True):
        verdict = "unchanged"
    slices = [
        dict(units=x["units"], gain=direction * (x["selected"] - x["strong"]))
        for x in audit.get("unit_slices", [])
    ]
    return dict(
        group=identity,
        direction=direction,
        gain=gain,
        verdict=verdict,
        slices=slices,
        changed=audit.get("changed_predictions"),
        metric=audit["metric"],
    )


def compare(jobs):
    """Descriptive ordering within matched groups. Never promote a model using audit data."""
    groups = {}
    for j in jobs:
        d = j.get("data") or {}
        if j["status"] != "done" or not d.get("group") or not d.get("audit"):
            continue
        grp = groups.setdefault(
            d["group"],
            dict(
                group=d["group"],
                metric=d["metric"],
                direction=d["direction"],
                split=d.get("split"),
                rows=[],
            ),
        )
        elapsed = j["ended"] - j["started"] if j["ended"] and j["started"] else None
        grp["rows"].append(dict(id=j["id"], value=d["audit"]["selected"], elapsed=elapsed))
    for group in groups.values():
        direction = group["direction"]
        rows = group["rows"]
        rows.sort(
            key=lambda r: (-direction * r["value"], r["elapsed"] if r["elapsed"] is not None else math.inf)
        )
        for r in rows:
            r["gap"] = direction * (rows[0]["value"] - r["value"])
        for r in rows:
            r["efficient"] = r["elapsed"] is not None and not any(
                other["elapsed"] is not None
                and other["elapsed"] <= r["elapsed"]
                and other["gap"] <= r["gap"]
                and (other["gap"] < r["gap"] or other["elapsed"] < r["elapsed"])
                for other in rows
            )
    return sorted(groups.values(), key=lambda g: -len(g["rows"]))


def custom(points, total=None):
    """Keep distinct training stages. Duplicate steps replace an earlier observation."""
    layers = {}
    for step, metric, value, stage in points:
        layers.setdefault((metric, stage), {})[step] = value
    series = []
    for (name, stage), values in layers.items():
        ordered = sorted(values.items())
        last, current = ordered[-1]
        series.append(
            dict(
                metric=name,
                stage=stage,
                step=last,
                value=current,
                change=current - ordered[0][1],
                minimum=min(values.values()),
                maximum=max(values.values()),
                n=len(ordered),
            )
        )
    data = dict(points=points, series=series)
    if total:
        data["steps"] = total
    return data


def distribution(jobs):
    elapsed = [
        j["ended"] - j["started"] for j in jobs if j["status"] == "done" and j["ended"] and j["started"]
    ]
    return dict(
        median_seconds=median(elapsed) if elapsed else None,
        cpu_seconds=sum(j["cpu"] or 0 for j in jobs),
        visible=len(jobs),
    )


def suggestions(metric, split, folds, tests):
    """Explain potential development checks. Do not accept held data or change the search policy."""
    ideas = []
    if split == "time":
        ideas.append("skforecast")
    if metric == "log_loss":
        ideas.append("temperature-calibration")
    best = max if metric in ("accuracy", "ndcg10") else min
    # Tied winners in a fold do not demonstrate instability. Require no common winner.
    values = list(folds.values())
    if values and min(map(len, values)) > 1 and len(set(map(len, values))) == 1:
        winners = set(range(len(values)))
        for fold in zip(*values):
            winners &= {i for i, x in enumerate(fold) if x == best(fold)}
        if not winners:
            ideas.append("nested-eval")
    if len(tests) >= 2 and not any(t["stable"] and t["gain"] > 0 for t in tests):
        ideas.append("learning-curves")
    return ideas


class MemoryTrace:
    """Bound storage by doubling the bucket width. Retain the time and height of each peak."""

    def __init__(self):
        self.width = 1
        self.buckets = {}

    def add(self, seconds, gib):
        index = int(seconds // self.width)
        if index not in self.buckets or self.buckets[index][1] < gib:
            self.buckets[index] = (round(seconds, 2), round(gib, 5))
        while len(self.buckets) > 120:
            self.width *= 2
            old = self.buckets
            self.buckets = {}
            for i, point in old.items():
                if i // 2 not in self.buckets or self.buckets[i // 2][1] < point[1]:
                    self.buckets[i // 2] = point

    def dump(self):
        return json.dumps(dict(width=self.width, rss=list(self.buckets.values())), separators=(",", ":"))
