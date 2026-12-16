"""Frozen menus, paired controls, bounded allocation and replayable prediction choices."""
from dataclasses import asdict, replace
from itertools import combinations
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from ..deep_eda.checks import interval, lower_gain, resamples
from ..deep_eda.encoding import relative_gain
from ..idea_memory import fingerprint
from .agents import BRANCHES, studies
from .budget import valid_limits
from .discovery import masked, signature, value, risk
from .models import Fold, Recipe, evaluate

POLICIES = ("strong", "adaptive", "uniform", "random", "direct", "panel")
SHARES = {"start": .20, "search": .40, "confirm": .25, "export": .15}


def branches(s, policy, seed, nominations):
    rng = np.random.default_rng(seed)
    menu = s["menu"]
    groups = {}
    evidence = s["memory"]

    def priority(k):
        baseline, recipe, _ = menu[k]
        memo = evidence.get(baseline, {}).get(recipe.key, {})
        return -memo.get("adjustment", 0.)

    for role, name in BRANCHES.items():
        rows = [k for k in menu if k.startswith(name+"-")]
        if policy == "random":
            rng.shuffle(rows)
        elif policy == "panel":
            chosen = nominations[role]["id"]
            if chosen not in rows:
                raise ValueError(f"Unknown {name} nomination")
            rows.sort(key=lambda k: k != chosen)
        elif policy in ("adaptive", "uniform"):
            rows.sort(key=priority)
        if rows:
            groups[name] = rows
    if policy in ("direct", "panel"):
        key = nominations["direct" if policy == "direct" else "engineer"]["id"]
        if key not in menu or (policy == "panel" and key not in [v[0] for v in groups.values()]):
            raise ValueError("Invalid first trial")
        name = key.split("-")[0]
        groups[name].sort(key=lambda k: k != key)
        groups = {name: groups.pop(name), **groups}
    return groups


def choose(groups, tried, policy, *, quality=False):
    available = [k for k in groups if groups[k]]
    seen = {t["branch"] for t in tried}
    for b in available:
        if b not in seen:
            return b
    if policy in ("adaptive", "panel"):
        # Shrink early estimates, penalize expensive repetitions and count new predictions once.
        def utility(b):
            rows = [r for r in tried if r["branch"] == b]
            gain = sum(np.clip(r["gain_vs_parent"] or 0., -.25, .25) for r in rows if r["different"])
            cost = sum(r["seconds"] for r in rows)/max(.001, sum(r["seconds"] for r in tried))
            novel = sum(r["different"] for r in rows)/len(rows)
            return gain/(len(rows)+1)+.04/(1+len(rows))**.5+.01*novel-(0. if quality else .01*cost)
        return max(available, key=utility)
    return min(available, key=lambda b: sum(t["branch"] == b for t in tried))


class Bank:
    """Fit once per recipe. Each replay charges the same cold recipe cost to that arm."""
    def __init__(self, d, state, control=None):
        self.domain = state["packet"]["domain"]
        self.d = masked(d, np.r_[d.search, d.check])
        self.state = state
        self.n = len(d.check)
        self.rows = np.r_[d.check, d.audit]
        self.fold = Fold(masked(d, d.search), d.search, self.rows, self.domain, state["period"], control)
        self.pred, self.cost = {}, {}

    def fetch(self, r):
        if r not in self.pred:
            before = monotonic()
            with threadpool_limits(1):
                p = self.fold.predict(r)
            self.cost[r] = monotonic()-before
            self.pred[r] = p
        return self.pred[r], self.cost[r]

    def error(self, p):
        return evaluate(self.d, self.domain, self.d.check, p[:self.n])


def contrast(bank, ref, p, tests):
    d = bank.d
    before, after = bank.error(ref), bank.error(p)
    gain = relative_gain(d, before, after)
    lower = lower_gain(d, before, after, max(1, tests))
    _, draws = resamples(d, d.check, before, after, 1000)
    width = None
    if draws is not None:
        change = risk(d, before)-risk(d, after)
        width = float(max(abs(np.quantile(draws[0]-draws[1], [.025, .975])-change)))
    halves = []
    units = d.units[d.check]
    for part in np.array_split(np.unique(units), 2):
        take = np.isin(units, part)
        halves.append(relative_gain(d, before[take], after[take]) if len(part) >= 5 else None)
    return dict(control=value(d, bank.domain, before), candidate=value(d, bank.domain, after),
                halves=halves, stable=all(g is not None and g > d.spec.margin for g in halves),
                gain=gain, lower=lower, half_width=width, clear=bool(
                    gain is not None and gain > d.spec.margin and lower is not None and lower > 0))


def lesson(bank, trial):
    pair = trial["paired"]
    if pair["half_width"] is None:
        return None
    s, d = bank.state, bank.d
    parent = trial["parent"]
    ctx = s["contexts"][parent]
    loss = 1-pair["control"] if ctx["direction"] == "max" else pair["control"]
    return dict(**ctx, method=trial["method"], family=s["family"], control=pair["control"],
                candidate=pair["candidate"], half_width=pair["half_width"], margin=d.spec.margin*max(0., loss),
                split_sha256=fingerprint([s["family"], d.spec.seed, d.search.tolist(), d.check.tolist()]),
                report="arena16-"+s["proposals_sha256"][:24], panel="paired-development")


def run(bank, *, policy="adaptive", trials=5, random=0, guard=True, nominations=None,
        budget=300., overhead=0., until=None, purpose="production", quality=False):
    """Never use audit outcomes for selection or report an unfinished trial as on budget."""
    if policy not in POLICIES or not valid_limits(budget, trials):
        raise ValueError("Invalid policy, trial cap or budget")
    if guard not in (True, False, "stable"):
        raise ValueError("Invalid gate")
    # Accept the open exchange spellings while preserving the original guard behavior.
    purpose = {"research": "production", "competition": "contest"}.get(purpose, purpose)
    if purpose not in ("production", "contest"):
        raise ValueError("Unknown decision purpose")
    d, s = bank.d, bank.state
    groups = branches(s, policy, d.spec.seed+random+841, nominations or {})
    launch, spent = {}, s["preprocess_seconds"]+sum(s["costs"].values())
    trace, timed_out = [], []
    began = monotonic()
    elapsed = lambda: max(spent, budget-(until-monotonic())) if until is not None else spent
    keep = lambda: elapsed() < budget*(1-SHARES["export"])
    for k, r in s["starters"].items():
        if launch and not keep():
            timed_out.append(k)
            break
        pred, cost = bank.fetch(r)
        spent += cost
        launch[k] = pred
        trace.append(dict(step=k, seconds=elapsed(), incumbent=k if len(launch) == 1 else
                          min(launch, key=lambda a: bank.error(launch[a]).mean())))
    if "boost" in launch:
        launch["mean"] = (launch["linear"]+launch["boost"])*.5
    check = {k: value(d, bank.domain, bank.error(p)) for k, p in launch.items()}
    protected = "user" if "user" in launch else "linear"
    best = min(launch, key=lambda k: bank.error(launch[k]).mean())
    if protected == "user" and purpose == "production" and best != protected and not contrast(
            bank, launch[protected], launch[best], len(launch)+min(trials, len(s['menu']))*3)["clear"]:
        best = protected
    chosen, current = best, launch[best]
    trace.append(dict(step="strong", seconds=elapsed(), incumbent=chosen))
    if purpose == "production" and protected == "user" and guard is not True:
        raise ValueError("A production user model requires guarded comparisons")
    originals = [signature(z[:bank.n]) for z in launch.values()]
    tested, exercises, records, known = [], {}, [], set(originals)
    sources = studies(s["packet"])
    spent += overhead
    # Borrow unused starter time for discovery. Hold back the requested confirmation and export shares.
    cutoff = budget*(SHARES["start"]+SHARES["search"])
    transfer = int("transfer-specialist" in s["menu"])
    if transfer:
        sources["transfer-specialist"] = ["benchmarks/system/arena16/extra/",
                                           "Cross-family follow-up. Count every fit and retain failed transfers."]
    limit = min(trials, sum(map(len, groups.values()))+transfer) if policy != "strong" else 0
    tests = max(1, 4*limit+len(launch)+int(quality))
    while len(tested) < limit and (any(groups.values()) or transfer):
        if elapsed() >= cutoff:
            timed_out.extend(k for ids in groups.values() for k in ids)
            if transfer:
                timed_out.append("transfer-specialist")
            break
        if transfer and (len(tested) == limit-1 or not any(groups.values())):
            branch, key, transfer = "transfer", "transfer-specialist", 0
        else:
            branch = choose(groups, tested, policy, quality=quality)
            key = groups[branch].pop(0)
        base, recipe, why = s["menu"][key]
        if base not in launch:
            timed_out.append(key)
            continue
        p, cost = bank.fetch(recipe)
        spent += cost
        extra = None
        if recipe.operator == "interaction":
            if not keep():
                timed_out.append(key)
                break
            control, c = bank.fetch(replace(recipe, operator="marginals"))
            cost += c
            spent += c
            extra = contrast(bank, control, p, tests)
        before = monotonic()
        parent = contrast(bank, launch[base], p, tests)
        strong = contrast(bank, launch[best], p, tests)
        sig = signature(p[:bank.n])
        distinct = sig not in known
        known.add(sig)
        # One separate blend contrast, always against the original strong choice.
        blend = .5*(launch[best]+p)
        mixed = contrast(bank, launch[best], blend, tests)
        is_new = not np.allclose(p[:bank.n], launch[base][:bank.n], rtol=1e-8, atol=1e-10)
        attempt = dict(id=key, parent=base, method=recipe.key, recipe=asdict(recipe), branch=branch, mechanism=why,
                       source=sources.get(key), falsifier="No paired check gain or unstable across independent units",
                       paired=parent, strong=strong, marginals=extra, blend=mixed, seconds=cost, different=distinct,
                       changes_parent=is_new, gain_vs_parent=parent["gain"], check_sha256=sig)
        tested.append(attempt)
        record = lesson(bank, attempt)
        if record:
            records.append(record)
        exercises[key] = (recipe, p)
        def eligible(pair):
            if guard == "stable":
                return pair["stable"]
            return pair["clear"] if guard else (pair["gain"] or 0.) > d.spec.margin
        if distinct and (not extra or eligible(extra)) and eligible(parent):
            for name, output, assessment in [(key, p, strong), (key+"+strong", blend, mixed)]:
                if eligible(assessment) and bank.error(output).mean() < bank.error(current).mean():
                    chosen, current = name, output
        spent += monotonic()-before
        trace.append(dict(step=key, seconds=elapsed(), incumbent=chosen))
    recipes = dict(s["starters"])
    recipes.update({k: r for k, (r, _) in exercises.items()})

    def parts(label):
        if label == "mean":
            return [(k, .5) for k in ("boost", "linear")]
        if label.endswith("+strong"):
            return [(label.split("+")[0], .5)]+[(k, w/2) for k, w in parts(best)]
        return [(label, 1.)]

    def bundle(label):
        return [dict(weight=w, **asdict(recipes[k])) for k, w in parts(label)]

    final = set(k for k, _ in parts(chosen))
    status = {k: dict(retrieved=True, executable=True, fitted=k in exercises,
                      selected=k in final, different=next((x["different"] for x in tested if x["id"] == k), None))
              for k in s["menu"]}
    predictions = {**launch, **{k: p for k, (_, p) in exercises.items()}, "strong": launch[best],
                   "selected": current, "backup": launch[protected]}
    result = dict(policy=policy, purpose=purpose, guard=guard, chosen=chosen, strong=best, backup=protected,
                  check=check, check_score=value(d, bank.domain, bank.error(current)),
                  recipes=bundle(chosen), backup_recipes=bundle(protected), strong_recipes=bundle(best),
                  trajectory=trace, proposals=status, trials=tested, comparisons=records,
                  allocation=dict(shares=SHARES, seconds=elapsed(), actual_decide_seconds=monotonic()-began,
                                  hosted_seconds=overhead, seconds_limit=budget, over_budget=elapsed() > budget,
                                  skipped=timed_out), check_signatures={k: signature(v[:bank.n]) for k, v in predictions.items()})
    return result, predictions


def grade(d, domain, outputs):
    """Call only after decision and forecasts are frozen. Never writes to development memory."""
    y = {k: evaluate(d, domain, d.audit, p[-len(d.audit):]) for k, p in outputs.items()}
    pairs = {}
    for ref in ("strong", "backup"):
        pairs[ref] = dict(gain=relative_gain(d, y[ref], y["selected"]),
                          **interval(d, y[ref], y["selected"]))
    return dict(scores={k: value(d, domain, loss) for k, loss in y.items()}, paired=pairs)


def protect(d, domain, incumbent, challenger, *, screens):
    """Choose one of three weights using check arrays only. External systems keep their own serving code."""
    if type(screens) is not int or screens < 1:
        raise ValueError("Supply the number of predictions screened before the contest")
    original = evaluate(d, domain, d.check, incumbent)
    evaluate(d, domain, d.check, challenger)
    trials = []
    for weight in (.5, 1.):
        pred = (1-weight)*incumbent+weight*challenger
        costs = evaluate(d, domain, d.check, pred)
        lower = lower_gain(d, original, costs, 2*screens)
        gain = relative_gain(d, original, costs)
        accepted = lower is not None and lower > 0 and gain is not None and gain > d.spec.margin
        trials.append(dict(weight=weight, gain=gain, lower=lower, accepted=accepted))
    selected = max((x for x in trials if x["accepted"]), key=lambda x: x["gain"], default=None)
    return dict(challenger_weight=selected["weight"] if selected else 0., comparisons=trials,
                incumbent_sha256=signature(incumbent), challenger_sha256=signature(challenger))
