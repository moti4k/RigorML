"""One trusted Linux child. Its only table has all audit labels replaced."""

import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

CAP = 4.0


def normalize(p):
    p = np.asarray(p, dtype=float)
    if (
        p.ndim != 2
        or not np.isfinite(p).all()
        or p.min() < 0
        or not np.allclose(p.sum(1), 1, atol=1e-7, rtol=0)
    ):
        raise ValueError("Invalid probabilities")
    p = np.maximum(p, 1e-6)
    return p / p.sum(1, keepdims=True)


def elapsed():
    return time.process_time() - START


def score_validation(x, y, estimator, *args):
    # A rare fit class can be absent on the tuning side of development.
    from sklearn.metrics import log_loss

    probs = estimator.predict_proba(x)
    loss = log_loss(y, probs, labels=estimator.classes_)
    return loss, {"log_loss": loss}


def search(d, validation):
    x = d.x.to_numpy(dtype=float)
    enc = SimpleImputer(strategy="median")
    fit = enc.fit_transform(x[d.search])
    query = enc.transform(x[np.r_[d.check, d.audit]])
    scaler = StandardScaler()
    fit = scaler.fit_transform(fit)
    query = scaler.transform(query)
    budget = 0.8 * (CAP - elapsed())
    if budget <= 0:
        raise TimeoutError
    model = AutoML()
    model.fit(
        X_train=fit,
        y_train=d.y[d.search].copy(),
        X_val=query[validation].copy(),
        y_val=d.y[d.check[validation]].copy(),
        task="classification",
        eval_method="holdout",
        metric=score_validation,
        sample=False,
        retrain_full=False,
        ensemble=False,
        max_iter=512,
        time_budget=budget,
        seed=d.spec.seed,
        n_jobs=1,
        verbose=0,
        log_file_name="",
        estimator_list=["lgbm", "extra_tree", "rf", "lrl2"],
    )
    probabilities = model.predict_proba(query)
    if list(model.classes_) != list(range(d.width)):
        raise ValueError("Unexpected FLAML output order")
    return normalize(probabilities), dict(
        learner=model.best_estimator,
        iterations=dict(model._iter_per_learner),
        tune_rows=len(validation),
        requested_wall=budget,
    )


def execute(arm, folder):
    card = json.loads((folder.parent / "card.json").read_bytes())
    data = folder.parent / "masked.csv"
    d = Design(pd.read_csv(data), contract(card))
    query = np.r_[d.check, d.audit]
    binding = hashlib.sha256(query.astype("<i8").tobytes()).hexdigest()
    info = dict(layout=binding, classes=d.labels.tolist())
    if arm == "arena":
        deadline = time.monotonic() + max(0, CAP - elapsed())
        state = discovery.start(d, "table", family=card["family"], deadline=deadline)
        result, bank = decision.run(
            decision.Bank(d, state),
            policy="adaptive",
            trials=5,
            budget=CAP,
            until=deadline,
            purpose="contest",
        )
        info.update(selected=result["chosen"], trials=len(result["trials"]))
        return dict(arena=normalize(bank["selected"])), info
    n = len(d.check)
    if arm == "flaml":
        pred, auto = search(d, np.arange(n))
        return dict(flaml=pred), dict(**info, auto=auto)
    exchange = folder / "exchange"
    open_search.export(exchange, data, card)
    bank = {}
    for name in ["native", *recipes.ORDER]:
        recipes.fit(exchange, name, d.spec.seed)
        bank[name] = open_search.native(
            (name, Path(recipes.__file__), folder / (name + ".csv")), d
        )[1]
    dev = discovery.masked(d, d.check)
    check = {k: v[:n] for k, v in bank.items()}
    if arm == "previous":
        picked = open_search.select(dev, card, check, "native")["selected"]
        rule = stacking.allocate(dev, card, check)
        vote = portfolio.weights(dev, card, check)
        info.update(selected=picked, stack=rule, vote=vote)
        return dict(
            previous=bank[picked],
            native=bank["native"],
            boost=bank["histogram"],
            vote=portfolio.blend(bank, vote),
            stack=portfolio.blend(bank, rule["weights"]),
        ), info
    if arm != "hybrid":
        raise ValueError("Unknown arm")
    tune, keep = stacking.partition(dev)
    local = stacking.allocate(dev, card, check, reserve=True)
    out = {"local": portfolio.blend(bank, local["weights"])}
    info["local"] = local
    if CAP - elapsed() >= 0.25:
        bank["external"], info["auto"] = search(d, tune)
        check["external"] = bank["external"][:n]
        out["embedded"] = bank["external"]
    else:
        info["auto"] = None
    rule = stacking.allocate(dev, card, check, reserve=True)
    chosen = min(
        bank, key=lambda k: evaluate(dev, "table", d.check[keep], check[k][keep]).mean()
    )
    info.update(stack=rule, selected=chosen)
    out.update(hybrid=portfolio.blend(bank, rule["weights"]), pick=bank[chosen])
    return out, info


if __name__ == "__main__":
    arm, path, cpu = sys.argv[1:]
    folder = Path(path)
    os.sched_setaffinity(0, {int(cpu)})
    from ml_system.arena import discovery, decision
    from ml_system.arena.bundle import contract
    from ml_system.arena.models import evaluate
    from ml_system.deep_eda.design import Design

    if arm in ("flaml", "hybrid"):
        from flaml import AutoML
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
    if arm in ("previous", "hybrid"):
        from ml_system.auto import stacking, portfolio, open_search
        from benchmarks.system.auto.history import recipes
    with threadpool_limits(1):
        signal.signal(signal.SIGPROF, signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_PROF, CAP)
        START = time.process_time()
        wall = time.monotonic()
        try:
            predictions, info = execute(arm, folder)
            np.savez(folder / "predictions.npz", **predictions)
            (folder / "details.json").write_text(json.dumps(info, allow_nan=False))
        except TimeoutError:
            sys.exit(124)
        clock = dict(cpu=elapsed(), wall=time.monotonic() - wall)
        (folder / "meter.json").write_text(json.dumps(clock))
        if elapsed() > CAP:
            sys.exit(124)
        signal.setitimer(signal.ITIMER_PROF, 0)
