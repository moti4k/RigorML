"""Reproduce the two fixed panels offline, checking decisions and grouping split repeats first."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

import numpy as np
from scipy.stats import rankdata

from .data import HOME, SOURCES, SEEDS
from ml_system.idea_memory import fingerprint

FROZEN = {"pilot": "2c0a2822a64bda94a044f60d8be2a518d31d947d4c49d7d73f9f2fd71fb37162",
          "confirm": "6c4a2714f873c372e48b295aee72ca8217a9f293acf53cff19449d1eb3cfa7b9"}
PAIRS = [("arena", ref) for ref in ("strong", "eda15", "linear", "boost", "random", "equal", "no_memory")]
PAIRS += [(k, "strong") for k in ("open", "stable", "direct", "panel", "first")]
PAIRS += [("panel", "direct"), ("panel_proposal", "direct_proposal"), ("first_proposal", "direct_proposal"),
          ("strong", "eda15"), ("stable", "arena"), ("open", "arena")]


def raw(wave):
    src = HOME/wave
    f = src/"freeze.json"
    if sha256(f.read_bytes()).hexdigest() != FROZEN[wave]:
        raise ValueError("Frozen decisions changed")
    keys = {(n, s) for n, r in SOURCES.items() if r["wave"] == wave
            for s in (SEEDS[:1] if r["domain"] == "forecast" else SEEDS)}
    agents = json.loads((src/"agents.json").read_text())
    packets = json.loads((src/"packets.json").read_text())
    records = []
    for row, grade in zip(json.loads(f.read_text()), json.loads((src/"scores.json").read_text()), strict=True):
        name, seed = row["name"], row["seed"]
        keys.remove((name, seed))
        host = agents["choices"][name]
        if seed == SEEDS[0] and not (row["packet"] == host["packet"] == fingerprint(packets[name])):
            raise ValueError("Inconsistent discovery packet")
        if (grade["name"] != name or grade["seed"] != seed or fingerprint(row) != grade["freeze"] or
                set(grade["scores"]) != set(row["exact"])):
            raise ValueError("Unbound score")
        scores = grade["scores"]
        losses = {k: (1-v if row["metric"] == "ndcg10" else v) for k, v in scores.items()}
        if not all(np.isfinite(v) and v >= -1e-10 for v in losses.values()):
            raise ValueError("Bad score")
        for arm, path in row["trajectory"].items():
            if row["predictions"][arm] != row["predictions"][path[-1][-1]]:
                raise ValueError("Last trajectory forecast differs")
        losses["random"] = float(np.mean([losses[f"random{j}"] for j in range(3)]))
        records.append(dict(row=row, scores=scores, loss=losses))
    if keys:
        raise ValueError("Missing tasks")
    return records, agents


def difference(a, b):
    return 200*(a-b)/(a+b) if a+b > 1e-14 else 0.


def compare(records, candidate, reference):
    results = defaultdict(list)
    for r in records:
        if {candidate, reference} <= set(r["loss"]):
            results[r["row"]["name"]].append(difference(r["loss"][reference], r["loss"][candidate]))
    tasks = {n: float(np.mean(x)) for n, x in results.items()}
    v = np.array(list(tasks.values()))
    rng = np.random.default_rng(160)
    ci = np.quantile(rng.choice(v, size=(10000, len(v)), replace=True).mean(axis=1), [.025, .975])
    return dict(n=len(tasks), mean=float(v.mean()), median=float(np.median(v)), interval=ci.tolist(),
                wins=int(sum(v > .5)), ties=int(sum(abs(v) <= .5)), losses=int(sum(v < -.5)),
                unchanged=int(sum(abs(v) <= 1e-9)), worst=min(tasks.items(), key=lambda t: t[1]),
                best=max(tasks.items(), key=lambda t: t[1]), tasks=tasks)


def summary(wave):
    rows, agents = raw(wave)
    pairs = {a+"/"+b: compare(rows, a, b) for a, b in PAIRS}
    timings = {k: np.percentile([r["row"]["seconds"][k] for r in rows if k in r["row"]["seconds"]],
                                [0, 50, 100]).tolist() for k in ("arena", "equal", "strong", "panel", "direct")}
    funnel = defaultdict(Counter)
    variants = Counter()
    changes = Counter()
    by_task = defaultdict(list)
    methods = ["strong", "arena", "stable", "open", "random", "equal", "boost", "linear"]
    for entry in rows:
        rec, loss = entry["row"], entry["loss"]
        by_task[rec["name"]].append(rankdata([loss[k] for k in methods]))
        for key, info in rec["status"].items():
            branch = key.split("-")[0]
            bucket = funnel[branch]
            bucket["listed"] += 1
            for col in ("executable", "fitted", "different", "selected"):
                bucket[col] += int(bool(info[col]))
            if info["fitted"]:
                trial = next(t for t in rec["trials"] if t["id"] == key)
                delta = difference(loss[trial["parent"]], loss["trial-"+key])
                bucket["better_than_parent"] += int(delta > .5)
                bucket["worse_than_parent"] += int(delta < -.5)
            if info["selected"]:
                variants[key] += 1
        for arm in rec["choices"]:
            if arm in loss:
                changes[arm] += int(rec["predictions"][arm] != rec["predictions"]["strong"])
        for arm in ("equal", "no_memory"):
            changes[arm+"_order"] += int(rec["steps"][arm] != rec["steps"]["arena"])
            changes[arm+"_prediction"] += int(rec["predictions"][arm] != rec["predictions"]["arena"])
    hosts = {}
    for typ in ("direct", "panel"):
        costs = [r for g in agents["costs"] for r in g["receipts"] if (r["role"] == "direct") == (typ == "direct")]
        hosts[typ] = dict(calls=len(costs), elapsed=sum(c["seconds"] for c in costs),
                          usage={k: sum(u.get(k, 0) for c in costs for u in c["usage"])
                                 for k in ("input_tokens", "output_tokens", "cached_input_tokens")})
    ranks = np.mean([np.mean(xs, axis=0) for xs in by_task.values()], axis=0)
    return dict(wave=wave, tasks=len(by_task), splits=len(rows), comparisons=pairs, changes=changes, hosts=hosts,
                mean_rank=dict(zip(methods, ranks.tolist())), funnel=dict(funnel), selected=variants, seconds=timings)


if __name__ == "__main__":
    print(json.dumps({w: summary(w) for w in FROZEN}, indent=2, allow_nan=False))
