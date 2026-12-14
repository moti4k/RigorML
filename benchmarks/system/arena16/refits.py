"""Fit frozen extension recipes on the same development rows. Archived code requires prior manual review."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from ml_system.arena.bundle import forecast, sha
from ml_system.arena.discovery import value
from ml_system.arena.models import Fold, Recipe, evaluate
from ml_system.arena.decision import protect
from ml_system.arena.discovery import masked
from ml_system.challenge_worker import load_entry
from ml_system.idea_memory import fingerprint
from ml_system.lab_models import construct, extras
from ml_system.recipes import build, compatible
from ml_system.runner import predictions
from ml_system.task import Task
from .data import SOURCES, prepare
from .extension import MORE
from .study import save


def refit(raw, root, receipts):
    SOURCES.update(MORE)
    cases = []
    for i, n in enumerate(MORE):
        key = f"task{i+1}"
        d, domain = prepare(raw, n)
        file = root/"entries"/key/"entry.py"
        if receipts[key] != sha(file):
            raise ValueError(f"{key} must first be reviewed")
        agent = json.loads(file.with_name("receipt.json").read_text())
        if agent["source"] != fingerprint(file.read_text()):
            raise ValueError("Entry differs from archived Codex output")
        old = json.loads((root/("legacy-"+key)/"comparison.json").read_text())
        arena = json.loads((root/(key+"-arena.json")).read_text())
        task = Task("anonymous", "target", d.spec.measure, d.spec.split, time=d.spec.time)
        before = monotonic()
        original = load_entry(file)
        labels = None if d.width == 1 else np.arange(d.width)
        incumbent = original(d.x.iloc[d.search].reset_index(drop=True), d.y[d.search].copy(), metric=d.spec.measure, seed=160)
        reference = predictions(incumbent, d.x.iloc[d.check].reset_index(drop=True), task, labels).reshape(len(d.check), d.width)
        check_fold = Fold(masked(d, d.search), d.search, d.check, domain, 12)
        candidate = np.zeros_like(reference)
        for part in arena["panel"]["recipes"]:
            opts = part.copy()
            weight = opts.pop("weight")
            candidate += weight*check_fold.predict(Recipe(**opts))
        routing = protect(d, domain, reference, candidate, screens=12)
        routing_seconds = monotonic()-before
        d.search = np.sort(np.r_[d.search, d.check])
        x = d.x.iloc[d.search].reset_index(drop=True)
        y = d.y[d.search].copy()
        q = d.x.iloc[d.audit].reset_index(drop=True)
        opts = {r.name: r for r in compatible(task, x, include_paired=True)}
        opts.update({r.name: r for r in extras(task, x)})
        legacy = [old["choices"][k] for k in old["selected"].split("+")]
        forecasts, seconds = {}, {}

        def predict(model):
            labels = None if d.width == 1 else np.arange(d.width)
            return predictions(model, q, task, labels).reshape(len(q), d.width)

        original = load_entry(file)
        before = monotonic()
        forecasts["codex"] = predict(original(x.copy(), y.copy(), metric=task.metric, seed=160))
        seconds["codex"] = monotonic()-before
        before = monotonic()
        preds = []
        for option in legacy:
            r = opts[option]
            model = construct(task, r, x, 160) if option.startswith("lab_") else build(task, r, 160)
            preds.append(predict(model.fit(x, y)))
        forecasts["lab15"] = np.mean(preds, axis=0)
        seconds["lab15"] = monotonic()-before
        for arm in ("adaptive", "panel", "strong"):
            before = monotonic()
            bundle = (arena["adaptive"]["strong_recipes"] if arm == "strong" else arena[arm]["recipes"])
            forecasts[arm] = forecast(d, d.x, {"domain": domain}, bundle)
            seconds[arm] = monotonic()-before
        weight = routing["challenger_weight"]
        forecasts["protected"] = (1-weight)*forecasts["codex"]+weight*forecasts["panel"]
        p = root/(key+"-matched.npz")
        with p.open("xb") as f:
            np.savez_compressed(f, **forecasts)
        cases.append(dict(task=key, source=n, fit=len(x), audit=len(q), metric=task.metric, original=receipts[key],
                          data=d.fingerprint, agent=agent, legacy=old, forecast=sha(p), costs=seconds, routing=routing, guard_seconds=routing_seconds,
                          arena={k: dict(chosen=v["chosen"], strong=v["strong"], plan=v["recipes"],
                                         steps=[t["id"] for t in v["trials"]]) for k, v in arena.items()}))
    save(root/"matched.json", cases)


def grade(raw, root, expected):
    SOURCES.update(MORE)
    path = root/"matched.json"
    if expected != sha(path):
        raise ValueError("Unexpected comparison digest")
    rows = []
    for item in json.loads(path.read_text()):
        key = item["task"]
        d, domain = prepare(raw, item["source"])
        path = root/(key+"-matched.npz")
        if item["forecast"] != sha(path) or d.fingerprint != item["data"]:
            raise ValueError("Data or prediction changed")
        with np.load(path, allow_pickle=False) as arrays:
            scores = {k: value(d, domain, evaluate(d, domain, d.audit, p)) for k, p in arrays.items()}
        rows.append(dict(name=item["source"], metric=d.spec.measure, decision=fingerprint(item), scores=scores))
    save(root/"matched-scores.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--reviewed", type=Path)
    group.add_argument("--grade")
    a = parser.parse_args()
    with threadpool_limits(1):
        if a.reviewed:
            refit(a.raw, a.root, json.loads(a.reviewed.read_text()))
        else:
            grade(a.raw, a.root, a.grade)


if __name__ == "__main__":
    main()
