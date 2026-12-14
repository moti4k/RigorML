"""Freeze decisions and numerical predictions before grading. No check or audit labels sent to Codex."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from ml_system.arena.decision import Bank, run
from ml_system.arena.discovery import masked, signature, start, value
from ml_system.arena.models import evaluate
from ml_system.deep_eda.engine import _screen, _select
from ml_system.deep_eda.encoding import losses, predict
from ml_system.idea_memory import fingerprint
from .data import SOURCES, SEEDS, prepare


def v15(d):
    """Frozen Deep EDA v1.5 guarded policy. Includes the text parsing fix. No agent or tuning."""
    work = masked(d, np.r_[d.search, d.check])
    r, blocks, picks, _, _, _ = _screen(work, None)
    reference = losses(work, work.check, predict(work, blocks.enc, work.search, work.check))
    p = [None]*len(picks)
    idx = _select(work, r, blocks, picks, reference, p, p, False)
    term = picks[idx][0] if idx is not None and r["terms"][idx]["eligible"] else None
    return (term.title if term else "linear"), predict(work, blocks.enc, work.search, work.audit,
                                                       blocks.matrix(term) if term else None)


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def freeze(raw, root, name, seed, agents, history):
    d, domain = prepare(raw, name, seed)
    key = f"{name}-{seed}"
    state = start(d, domain, family=name, period=4 if name == "UKgas" else 12, history=history)
    bank = Bank(d, state)
    hosted = agents["choices"].get(name) if seed == SEEDS[0] else None
    if hosted and hosted["packet"] != fingerprint(state["packet"]):
        raise ValueError(f"{key} discovery packet changed")
    policies = dict(strong=("strong", 0), arena=("adaptive", 4), equal=("uniform", 4), stable=("adaptive", 4),
                    open=("adaptive", 4), no_memory=("adaptive", 4),
                    random0=("random", 4), random1=("random", 4), random2=("random", 4))
    if hosted:
        policies.update(direct=("direct", 1), panel=("panel", 1), first=("adaptive", 1))
    row = dict(name=name, seed=seed, domain=domain, rows=len(d.x), metric=state["packet"]["metric"],
               data=d.fingerprint, packet=fingerprint(state["packet"]), proposals=state["proposals_sha256"],
               history=fingerprint(history), choices={}, seconds={}, trajectory={}, steps={}, comparisons=[])
    pred = {}
    if domain != "ranking":
        before = monotonic()
        row["choices"]["eda15"], pred["eda15"] = v15(d)
        row["seconds"]["eda15"] = monotonic()-before
    lookup = {}
    for arm, (policy, cap) in policies.items():
        charge = 0.
        if arm in ("direct", "panel"):
            for batch in agents["costs"]:
                if name in batch["tasks"]:
                    charge += sum(r["seconds"] for r in batch["receipts"] if
                                  (r["role"] == "direct") == (arm == "direct"))
        saved = state["memory"]
        if arm == "no_memory":
            state["memory"] = {}
        result, z = run(bank, policy=policy, trials=cap, guard="stable" if arm == "stable" else arm != "open", budget=300,
                        random=int(arm[-1]) if arm.startswith("random") else 0,
                        nominations=hosted, overhead=charge)
        state["memory"] = saved
        if result["allocation"]["over_budget"] or result["allocation"]["skipped"]:
            raise ValueError(f"Incomplete run {key} {arm}")
        row["choices"][arm] = result["chosen"]
        row["seconds"][arm] = result["allocation"]["seconds"]
        row["steps"][arm] = [t["id"] for t in result["trials"]]
        pred[arm] = z["selected"][-len(d.audit):]
        if arm in ("direct", "panel", "first"):
            # Measure the nominated raw recipe even when the common acceptance rule retains the starter.
            pred[arm+"_proposal"] = z[result["trials"][0]["id"]][-len(d.audit):]
        if arm == "strong":
            for k in ("boost", "linear", "local", "mean"):
                if k in z:
                    pred[k] = z[k][-len(d.audit):]
        if arm == "arena":
            row["comparisons"] = result["comparisons"]
            row["trials"] = result["trials"]
            row["status"] = result["proposals"]
            for t in result["trials"]:
                pred["trial-"+t["id"]] = z[t["id"]][-len(d.audit):]
        if arm in ("arena", "equal", "direct", "panel"):
            path = []
            for t in result["trajectory"]:
                choice = t["incumbent"]
                if choice.endswith("+strong"):
                    out = (z[choice.split("+")[0]]+z["strong"])*.5
                else:
                    out = z[choice]
                alias = lookup.setdefault(signature(out[-len(d.audit):]), f"path{len(lookup)}")
                pred[alias] = out[-len(d.audit):]
                path.append([t["step"], t["seconds"], alias])
            row["trajectory"][arm] = path
    row["predictions"] = {k: signature(p) for k, p in pred.items()}
    row["exact"] = {k: sha256(p.astype("<f8").tobytes()).hexdigest() for k, p in pred.items()}
    with (root/(key+".npz")).open("xb") as f:
        np.savez_compressed(f, **pred)
    save(root/(key+".json"), row)
    return row


def grade(raw, root, row):
    d, domain = prepare(raw, row["name"], row["seed"])
    if d.fingerprint != row["data"]:
        raise ValueError("Different dataset")
    key = f"{row['name']}-{row['seed']}"
    scores = {}
    with np.load(root/(key+".npz"), allow_pickle=False) as data:
        if set(data.files) != set(row["exact"]):
            raise ValueError("Unexpected arm")
        for arm, p in data.items():
            if sha256(p.astype("<f8").tobytes()).hexdigest() != row["exact"][arm]:
                raise ValueError("Prediction changed")
            scores[arm] = value(d, domain, evaluate(d, domain, d.audit, p))
    return dict(name=row["name"], seed=row["seed"], freeze=fingerprint(row), scores=scores)


def job(args):
    with threadpool_limits(1):
        return freeze(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "grade"])
    parser.add_argument("wave", choices=["pilot", "confirm"])
    parser.add_argument("raw", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--agents", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--expect")
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    file = args.root/"freeze.json"
    if args.phase == "grade":
        if not args.expect or sha256(file.read_bytes()).hexdigest() != args.expect:
            raise ValueError("Give the independently saved freeze.json SHA256")
        rows = [grade(args.raw, args.root, r) for r in json.loads(file.read_text())]
        save(args.root/"scores.json", rows)
        return
    agents = json.loads(args.agents.read_text())
    history = []
    if args.wave == "confirm":
        pilot = json.loads(args.pilot.read_text())
        if {r["name"] for r in pilot} != {n for n, v in SOURCES.items() if v["wave"] == "pilot"}:
            raise ValueError("Incorrect pilot panel")
        history = [t for r in pilot for t in r["comparisons"]]
    tasks = [(args.raw, args.root, n, s, agents, history) for n, r in SOURCES.items() if r["wave"] == args.wave
             for s in (SEEDS[:1] if r["domain"] == "forecast" else SEEDS)]
    if {t[2] for t in tasks} != set(agents["choices"]):
        raise ValueError("Incomplete hosted panel")
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(job, tasks))
    save(file, results)
    print(len(results), sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
