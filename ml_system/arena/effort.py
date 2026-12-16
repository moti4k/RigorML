"""One check comparison for an ensemble designed entirely on inner search folds."""

from contextlib import nullcontext
from dataclasses import asdict
from time import monotonic

import numpy as np
from joblib.externals.loky import ProcessPoolExecutor
from threadpoolctl import threadpool_limits

from ..auto.stacking import solve
from .decision import contrast
from .discovery import masked, signature
from .models import Fold, Recipe, evaluate


def _fit(d, fit, rows, domain, period, recipe):
    with threadpool_limits(limits=1):
        return Fold(masked(d, fit), fit, rows, domain, period).predict(recipe)


def _weights(d, domain, candidates):
    # Repeating the same forecasts must not earn a smaller penalty.
    unique = {}
    for recipe, p in candidates.items():
        unique.setdefault(signature(p), recipe)
    keys = list(unique.values())
    metric = d.spec.measure
    if metric == "mae":
        # Includes grouped ranking. Select on the true metric and use a fixed equal blend.
        ranked = sorted(keys, key=lambda k: evaluate(d, domain, d.val, candidates[k]).mean())[:3]
        return {k: 1 / len(ranked) for k in ranked}, "equal", None

    def optimize(subset):
        a = np.stack([candidates[r] for r in subset], axis=-1)
        return solve(a, d.y[d.val], metric, len(np.unique(d.units[d.val])))

    if metric == "accuracy":
        metric = "log_loss"
    w, gap = optimize(keys)
    if len(keys) > 3:
        keys = [keys[i] for i in np.argsort(-w, kind="stable")[:3]]
        w, gap = optimize(keys)
    return {k: float(v) for k, v in zip(keys, w) if v > 0}, metric, float(gap)


def extend(bank, result, outputs, before):
    """Keep earlier choices intact if time is short. Never pass the bank to a worker."""
    start = monotonic()
    report = result["effort"]
    d, domain, s = bank.fold.d, bank.domain, bank.state
    folds = d.folds
    limit = report["seconds"]
    report.update(incumbent=result["chosen"], fold_fits=0, stages=[], accepted=False)
    candidates = {r: s["oof"][k] for k, r in s["starters"].items()}
    operator = "local" if domain == "forecast" else "raw"

    def finish(status):
        report.update(status=status, extra_seconds=monotonic() - start)
        elapsed = monotonic() - before
        result["allocation"].update(seconds=elapsed, over_budget=elapsed > limit)
        result["trajectory"].append(dict(step="quality", seconds=elapsed, incumbent=result["chosen"]))

    # Own one pool for both recipes. Release it before refits, including on an
    # early return. A reusable global executor keeps nested launchers alive.
    workers = min(report["workers"], len(folds))
    env = {k + "_NUM_THREADS": "1" for k in ("OMP", "MKL", "OPENBLAS", "NUMEXPR")}
    manager = ProcessPoolExecutor(max_workers=workers, env=env) if workers > 1 else nullcontext()
    with manager as pool:
        def fit(recipe):
            jobs = [(d, fit, rows, domain, s["period"], recipe) for fit, rows in folds]
            if pool:
                futures = [pool.submit(_fit, *args) for args in jobs]
                parts = [f.result() for f in futures]
            else:
                parts = [_fit(*args) for args in jobs]
            p = np.concatenate(parts)
            report["fold_fits"] += len(parts)
            return p

        for recipe in (Recipe("deep_forest", operator), Recipe("slow_boost", operator)):
            estimate = s["costs"].get("boost", 0) * (4 if recipe.model == "slow_boost" else 1)
            if monotonic() - before + estimate >= limit * .60:
                return finish("search-reserve")
            t = monotonic()
            p = fit(recipe)
            candidates[recipe] = p
            report["stages"].append(dict(recipe=recipe.key, seconds=monotonic() - t, oof=signature(p)))
        if report.get("expansion"):
            from .expansion import explore
            occupied = set(candidates) | {r for _,r,_ in s["menu"].values()}
            report["exploration"] = explore(d, domain, candidates, report["expansion"],
                                            before + limit*.60, fit, occupied)
    with threadpool_limits(1):
        weights, objective, gap = _weights(d, domain, candidates)
    bundle = [dict(weight=w, **asdict(k)) for k, w in weights.items()]
    report.update(weights=bundle, objective=objective, gap=gap)
    pred = np.zeros_like(outputs["selected"], dtype=float)
    for recipe, w in weights.items():
        if monotonic() - before >= limit * .80:
            return finish("export-reserve")
        pred += w * bank.fetch(recipe)[0]
    pair = contrast(bank, outputs["selected"], pred, 4 * len(result["trials"]) + len(result["check"]) + 1)
    report["paired"] = pair
    if monotonic() - before >= limit * .85:
        return finish("export-reserve")
    name = "oof-ensemble"
    outputs[name] = pred
    result["check_signatures"][name] = signature(pred[:bank.n])
    accept = pair["clear"] or (result["purpose"] == "contest" and pair["stable"])
    if result["guard"] == "stable":
        accept = pair["stable"]
    if accept and (pair["gain"] or 0.) > d.spec.margin:
        report["accepted"] = True
        outputs["selected"] = pred
        result["check_signatures"]["selected"] = result["check_signatures"][name]
        result.update(chosen=name, recipes=bundle, check_score=pair["candidate"])
        for proposal in result["proposals"].values():
            proposal["selected"] = False
    finish("accepted" if report["accepted"] else "kept-incumbent")
