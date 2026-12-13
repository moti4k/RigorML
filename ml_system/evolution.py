"""Evaluate bounded Lab policy mutations. The supervisor owns splits, limits and scoring."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
from statistics import fmean
import unicodedata

import numpy as np
import pandas as pd

from . import lab
from .challenge import Run, lock, seal
from .fit_budget import sha
from .lab_agents import digest
from .sealed import read

LEVELS = ("knowledge", "skill", "coordination", "proposer")
START = {"general": lab.BASE, "specialists": {}}


def key(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Require nonempty lineage identifiers")
    return unicodedata.normalize("NFKC", value).strip().casefold()


def specialization(cfg):
    task = cfg["task"]
    return "text" if task.get("text") else task["split"]


def resolve(state, cfg):
    return state["specialists"].get(specialization(cfg), state["general"])


def records(root):
    events = []
    for i, path in enumerate(sorted((root / "events").glob("*.json"))):
        item = read(path)
        if path.name != f"{i:06}.json" or item["previous"] != (digest(events[-1]) if events else None):
            raise ValueError("Broken registry chain")
        if item["version"] != digest(item["active"]):
            raise ValueError("Changed registry state")
        events.append(item)
    return events


def append(root, events, state, **info):
    event = dict(**info, previous=digest(events[-1]) if events else None, active=state, version=digest(state))
    seal(root / "events" / f"{len(events):06}.json", event)
    events.append(event)
    return event


def current(root, cfg, family):
    timeline = records(root)
    if not timeline:
        raise ValueError("No versioned releases")
    state = timeline[-1]["active"]
    policy = resolve(state, cfg)
    if key(family) in policy.get("lineage", []):
        raise ValueError("This family contributed to the release. Use the original control for an exam.")
    return policy


def rollback(root, revision):
    with lock(root):
        past = records(root)
        state = next((e["active"] for e in past if e["version"] == revision), None)
        if state is None:
            raise ValueError("Unknown version")
        return append(root, past, state, action="rollback")["version"]


def fingerprint(csv):
    # Detect renamed columns and row shuffles of the same table. Declare related sources explicitly too.
    table = pd.read_csv(csv)
    columns = []
    for col in table:
        values = pd.util.hash_pandas_object(table[col], index=False).to_numpy()
        columns.append(sha256(np.sort(values).tobytes()).hexdigest())
    return digest(sorted(columns))


def register(plan, previous=()):
    if not plan.get("research") or not plan.get("cycles"):
        raise ValueError("Reserve development and evaluation sources separately")
    limit, minimum, severe = plan["max_fits"], plan["minimum"], plan["severe"]
    if (type(limit) is not int or limit < 1 or not 0 <= minimum < severe <= 1
            or plan.get("purpose") not in {"production", "contest"}):
        raise ValueError("Declare the global fit cap, purpose and normalized tolerances")
    cost = 0
    used = set(previous)
    cohorts = [plan["research"]]
    for cycle in plan["cycles"]:
        if cycle["level"] not in (*LEVELS, "auto") or cycle.get("scope", "general") not in (
                "general", "time", "group", "iid", "text"):
            raise ValueError("Unknown level or scope")
        if not cycle["cases"]:
            raise ValueError("No independent panel")
        cohorts.append(cycle["cases"])
    for idx, cases in enumerate(cohorts):
        new = set()
        owners = {}
        for case in cases:
            family = key(case["family"])
            csv = Path(case["csv"]).resolve(strict=True)
            cfg = case["config"]
            if cfg.get("exclude") or cfg.get("seed", 42) < 0:
                raise ValueError("Keep embargoed benchmarks out of learning")
            lineage = {"family:"+family, "file:"+sha(csv), "table:"+fingerprint(csv)}
            lineage.update("family:"+key(s) for s in case.get("related", []))
            if lineage & used or any(owners.setdefault(k, family) != family for k in lineage):
                raise ValueError("Repeated or related sources crossed a protected boundary")
            new.update(lineage)
            case.update(csv=str(csv), family=family, sha256=sha(csv))
            cost += cfg.get("max_fits", 12) * (2 if idx else 1)
        used.update(new)
    if cost > limit:
        raise ValueError(f"Insufficient fit budget. Need {cost} including both policies.")
    return dict(plan=plan, identities=sorted(used), reserved_fits=cost, implementation=lab.snapshot(),
                supervisor=sha(Path(__file__)), pandas=version("pandas"))


def observations(root):
    """Use recomputed development scores only. Final answers never enter the learner."""
    run = Run(root)
    slate = read(run.shortlist)
    _, _, _, scores = lab.coord.development(run)
    if any(v != slate["scores"].get(k) for k, v in scores.items()):
        raise ValueError("Development evidence changed")
    control = scores["control"]["pooled"]
    sign = 1 if run.task.higher else -1
    lessons = []
    for name, result in scores.items():
        if name == "control":
            continue
        score = result["pooled"]
        lessons.append(dict(recipe=run.attempt(name)["recipe"], family=run.run["lab"]["family"],
                            gain=sign*(score-control)/max(abs(score)+abs(control), 1e-12),
                            source=run.id, scope=specialization(run.cfg), evidence=run.result(name)["oof"]))
    return lessons


def propose(parent, evidence, level):
    """Mutate a data-only bundle. No candidate can edit the supervisor or run arbitrary code."""
    if not evidence:
        raise ValueError("No usable development evidence")
    by_recipe = defaultdict(lambda: defaultdict(list))
    for lesson in evidence:
        by_recipe[lesson["recipe"]][lesson["family"]].append(lesson["gain"])
    summary = [dict(recipe=r, gain=fmean(fmean(v) for v in rows.values()), families=len(rows))
               for r, rows in by_recipe.items()]
    summary.sort(key=lambda row: (-row["gain"], row["recipe"]))
    result = deepcopy(parent)
    ordered = list(parent["priorities"])
    if level == "auto":
        level = ordered[0]
    positive = [r["recipe"] for r in summary if r["gain"] > 0]
    negative = [r["recipe"] for r in summary if r["gain"] < 0]
    if level == "knowledge":
        result["lessons"] = summary
        result["depth"] = min(12, parent["depth"]+2)
        result["queries"] = [s.replace("_", " ") for s in positive[:2]]
    elif level == "skill":
        result["skill"] = dict(prefer=positive[:2], deprioritize=negative[:2], check="measure pooled fold gains")
    elif level == "coordination":
        result.update(instability=min(2., parent["instability"]+.25), extend=positive[:2],
                      components=2 if parent["components"] == 3 else 3)
    elif level == "proposer":
        # Compare descendants from the SAME parent and research observations.
        result["priorities"] = ordered[1:]+ordered[:1]
    else:
        raise ValueError("Unregistered level")
    return result


def variant(parent, evidence, level):
    new = propose(parent, evidence, level)
    if level == "proposer":
        # Only the updater is released if its child wins an independent full comparison.
        return propose(parent, evidence, "auto"), propose(new, evidence, "auto"), new
    return parent, new, new


def evaluate(rows, minimum, severe, *, specialized=False):
    """Resample families, never individual seeds. A failed side blocks promotion."""
    values = defaultdict(list)
    outside = []
    for row in rows:
        if row.get("error"):
            return dict(accept=False, reason="invalid_pair", error=row["error"])
        a, b = row["old"], row["new"]
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Nonfinite grades")
        gain = (b-a)*(1 if row["higher"] else -1)/max(1e-12, abs(a)+abs(b))
        if not row["eligible"]:
            outside.append(gain)
        else:
            values[row["family"]].append(gain)
    means = {k: fmean(v) for k, v in values.items()}
    if not means:
        return dict(accept=False, reason="no_eligible_sources")
    x = np.asarray(list(means.values()))
    rng = np.random.default_rng(10837)
    estimates = [rng.choice(x, size=(128, len(x))).mean(axis=1) for _ in range(32)]
    lower, upper = np.quantile(np.concatenate(estimates), [.025, .975]).tolist()
    reason = "accepted"
    if specialized and (not outside or any(abs(g) > 1e-12 for g in outside)):
        reason = "mixed_panel_required"
    elif len(x) < 5:
        reason = "insufficient_families"
    elif min(x) < -severe:
        reason = "severe_regression"
    elif lower <= minimum:
        reason = "unconfirmed"
    return dict(accept=reason == "accepted", reason=reason, families=means, lower=lower,
                upper=upper, mean=float(x.mean()), unaffected=len(outside))


def execute(job):
    root, case, rules, purpose, audit = job
    if sha(Path(case["csv"])) != case["sha256"]:
        raise ValueError("Case changed after registration")
    if not (root / "run.json").exists():
        lab.begin(root, case["csv"], case["config"], family=case["family"], purpose=purpose, rules=rules,
                  image=bool(case.get("image")))
    run = Run(root)
    if (run.run["source_sha256"] != case["sha256"] or run.run["lab"]["version"] != digest(rules)
            or run.run["lab"]["purpose"] != purpose or run.run["lab"]["family"] != case["family"]
            or any(run.cfg.get(k) != v for k, v in case["config"].items() if k != "task")
            or any(run.cfg["task"].get(k) != v for k, v in case["config"]["task"].items() if k != "features")
            or run.run["isolation"] == "phases"):
        raise ValueError("Task lineage mismatch")
    if not audit:
        lab.resume(root, "development")
        return observations(root)
    lab.resume(root)
    report = lab.resume(root, "verify")
    return dict(score=report["score"], control=report["control"], higher=run.task.higher,
                failed=report["failed"], folds=run.run["folds"], rows=run.run["files"],
                fits=report["fits_charged"], report=sha(run.report),
                seconds=sum(run.result(n).get("seconds", 0) for n in run.entries()))


def compare(panel, scope, results):
    rows = []
    for i, case in enumerate(panel):
        a, b = results[2*i:2*i+2]
        wrong = (a["failed"] or b["failed"] or any(a[k] != b[k] for k in ("folds", "rows", "higher", "control")))
        eligible = scope == "general" or specialization(case["config"]) == scope
        rows.append(dict(family=case["family"], eligible=eligible, higher=a["higher"], old=a["score"],
                         new=b["score"], error="failed_or_unmatched" if wrong else None, measurements=[a, b]))
    return rows


def inherit(parent):
    if parent is None:
        return START, [], None
    history = records(parent)
    registration = read(parent / "registration.json")
    if not history or history[0]["registration"] != digest(registration):
        raise ValueError("Invalid parent registration")
    if registration["implementation"] != lab.snapshot() or registration["supervisor"] != sha(Path(__file__)):
        raise ValueError("A different runtime needs a fresh baseline")
    return history[-1]["active"], registration["identities"], digest(history[-1])


def cycle(root, protocol, jobs=1, replay=False, parent_registry=None):
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    (root / "events").mkdir(exist_ok=True)
    with lock(root):
        timeline = records(root)
        plan = read(protocol)
        initial, previous, parent_hash = inherit(parent_registry)
        fixed = register(plan, previous=previous)
        contract = dict(**fixed, replay=replay, parent=parent_hash)
        lab.bind(root / "registration.json", contract)
        if not timeline:
            append(root, timeline, initial, action="baseline", registration=digest(contract))
        if timeline[0]["registration"] != digest(contract):
            raise ValueError("Changed registration")
        completed = {e["round"] for e in timeline if "round" in e}
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            works = [(root / f"research-{i}", c, resolve(initial, c["config"]), plan["purpose"], False)
                     for i, c in enumerate(plan["research"])]
            observations_by_case = list(pool.map(execute, works))
            evidence = [o for group in observations_by_case for o in group]
            for i, spec in enumerate(plan["cycles"]):
                if i in completed:
                    continue
                scope = spec.get("scope", "general")
                usable = [item for item in evidence if scope == "general" or item["scope"] == scope]
                state = timeline[-1]["active"]
                parent = state["general"] if scope == "general" else state["specialists"].get(scope, state["general"])
                old, new, replacement = variant(parent, usable, spec["level"])
                proposal = dict(previous=digest(state), parent=old, challenger=new, replacement=replacement,
                                level=spec["level"], scope=scope, evidence=usable)
                lab.bind(root / f"proposal-{i}.json", proposal)
                pairs = []
                for j, case in enumerate(spec["cases"]):
                    route = specialization(case["config"])
                    eligible = scope == route or (scope == "general" and route not in state["specialists"])
                    baseline = resolve(state, case["config"])
                    for side, rules in enumerate((old, new)):
                        folder = root / f"round-{i}-{j}-{side}"
                        pairs.append((folder, case, rules if eligible else baseline, plan["purpose"], True))
                rows = compare(spec["cases"], scope, list(pool.map(execute, pairs)))
                result = evaluate(rows, plan["minimum"], plan["severe"], specialized=scope != "general")
                accepted = result["accept"] and not replay
                active = deepcopy(state)
                if accepted:
                    replacement = dict(replacement, lineage=sorted({ident[7:] for ident in fixed["identities"]
                                                                    if ident.startswith("family:")}))
                    if scope == "general":
                        active["general"] = replacement
                    else:
                        active["specialists"][scope] = replacement
                append(root, timeline, active, action="promote" if accepted else "keep", round=i,
                       proposal=digest(proposal), result=result, rows=rows, replay=replay)
    return [{"version": e["version"], "action": e["action"], "result": e.get("result")} for e in timeline]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    run = cmd.add_parser("run")
    run.add_argument("registry", type=Path)
    run.add_argument("protocol", type=Path)
    run.add_argument("--jobs", type=int, default=1)
    run.add_argument("--parent", type=Path, help="Carry forward active policies and used source identities")
    run.add_argument("--replay", action="store_true", help="Exercise known sources with release disabled")
    undo = cmd.add_parser("rollback")
    undo.add_argument("registry", type=Path)
    undo.add_argument("version")
    status = cmd.add_parser("status")
    status.add_argument("registry", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        result = cycle(args.registry, args.protocol, args.jobs, args.replay, args.parent)
    elif args.action == "rollback":
        result = rollback(args.registry, args.version)
    else:
        result = [{k: e[k] for k in ("action", "version")} for e in records(args.registry)]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
