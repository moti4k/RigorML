"""The coordinator sees only development predictions until the slate is sealed."""
from itertools import combinations
import numpy as np

from . import challenge_policy as policy
from .challenge import CONTROL, verify
from .sealed import read


def initial(proposals):
    """Deduplicate implementations, retaining each independently registered rationale."""
    entries = {}
    for branch in ("a", "b"):
        p = proposals[branch]
        entries.setdefault(p["recipe"], []).append(branch)
    return [dict(recipe=r, authors=authors, why="guaranteed first test") for r, authors in entries.items()]


def development(run):
    folds = read(verify(run.root / "folds.json", run.run["folds"]))
    dev = run.data("dev")
    preds, scores = {}, {}
    for name in run.entries():
        row = run.result(name)
        if row["status"] != "ok":
            continue
        p = np.load(run.arms / name / "oof.npy", allow_pickle=False)
        checked = policy.dev_scores(run.task, dev, folds, run.labels, p)
        if checked != row["scores"]:
            raise ValueError("OOF scores disagree with predictions")
        preds[name], scores[name] = p, checked
    return dev, folds, preds, scores


def adapt(run, available, rules):
    """Prioritize robust signal or a dissimilar representation after a weak first round."""
    _, _, _, scores = development(run)
    base = scores.pop(CONTROL)
    screen = policy.screen(run.cfg, base, scores)
    margins = screen["development"]
    ranking = {n: v["gain"] - rules["instability"] * float(np.std(v["folds"])) for n, v in margins.items()}
    best = max(ranking, key=ranking.get, default=CONTROL)
    leader = run.result(best)["recipe"] or "custom"
    if not ranking or ranking[best] <= run.cfg["margin"]:
        pool = ["lab_boundary", "lab_shape", "lab_local", "linear_rare", "extra_trees_ordinal"]
        reason = "Uncertain first round. Explore a distinct inductive bias."
    elif leader.startswith("text_") or leader == "lab_boundary":
        pool = ["text_word_char", "lab_boundary", "text_char_stable", "text_word"]
        reason = "Check boundary sensitivity and multi-scale text."
    elif leader.startswith("hist") or leader.startswith("extra_trees"):
        pool = ["hist_frequency", "extra_trees_ordinal", "hist_ordinal", "lab_local"]
        reason = "Separate nonlinear signal from sensitivity to partitioning."
    else:
        pool = ["extra_trees_ordinal", "hist_ordinal", "lab_local", "lab_shape"]
        reason = "Test whether the strongest smooth model misses localized residuals."
    options = list(dict.fromkeys([*rules.get("extend", []), *pool, *sorted(available)]))
    recipe = next((r for r in options if r in available), None)
    if not recipe:
        return None
    return dict(recipe=recipe, authors=["coordinator"], why=reason, parent=best, utility=ranking)


def mix(forecasts, key):
    names = key.split("+")
    if len(set(names)) != len(names) or not 1 <= len(names) <= 3:
        raise ValueError("Invalid components")
    return np.mean([forecasts[n] for n in names], axis=0)


def shortlist(run, rules, purpose):
    dev, folds, preds, scores = development(run)
    base = scores[CONTROL]
    order = [CONTROL, *sorted(set(preds) - {CONTROL})]
    for size in range(2, min(len(order), rules["components"]) + 1):
        for names in combinations(order, size):
            key = "+".join(names)
            scores[key] = policy.dev_scores(run.task, dev, folds, run.labels, mix(preds, key))
    screen = policy.screen(run.cfg, base, {n: s for n, s in scores.items() if n != CONTROL})
    pool = screen["development"]
    # Fixed convex averages, never fit weights on holdout. Ties favor the original, then fewer models.
    def utility(k):
        return (-pool[k]["gain"], k.count("+"), k)
    top = min((k for k in pool if pool[k]["gain"] > policy.EPS), key=utility, default=CONTROL)
    strict = min((k for k in pool if pool[k]["eligible"]), key=utility, default=CONTROL)
    return dict(finalist=top if purpose == "contest" else strict, contest=top, conservative=strict,
                scores=scores, development=pool, purpose=purpose, run=run.id, receipts=run.receipts())


def choose(slate, details):
    candidate = slate["finalist"]
    supported = details["reason"] == "confirmed"
    if details["reason"] == "confirmation_failed" or (slate["purpose"] == "production" and not supported):
        candidate = CONTROL
    return dict(selected=candidate, backup=CONTROL, reason=details["reason"],
                uncertain=candidate != CONTROL and not supported)
