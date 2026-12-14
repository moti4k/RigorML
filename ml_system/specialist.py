"""Preserve a strong waveform classifier while searching for an improvement on the same folds."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import endurance as e
from . import repair


def specialist(x, y, query):
    model = repair.build("levels_changes", x)
    return model.fit(x, y).predict_proba(query)[:, 1] - .5


def study(x, y, folder, seed, budget, identity):
    if x.ndim != 2 or x.shape[1] < 10:
        raise ValueError("Provide complete, uniformly sampled waveforms of length at least 10")
    label = e.digest([identity, seed, sha256(Path(__file__).read_bytes()).hexdigest(),
                      sha256(Path(repair.__file__).read_bytes()).hexdigest(), repair.SEED])
    generic = e.train(x, y, folder, seed, budget, input_id=label)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y))
    path = folder / "specialist.json"
    if path.exists():
        r = json.loads(path.read_text())
        if r["hash"] != e.digest([label, r["values"]]):
            raise ValueError("Waveform control or inputs changed")
        base = np.array(r["values"])
    else:
        base = np.zeros(len(y))
        for fit, valid in folds:
            base[valid] = specialist(x[fit], y[fit], x[valid])
        e.lock(path, dict(values=base.tolist(), hash=e.digest([label, base.tolist()])))
    metric = "balanced_accuracy"
    choices = []
    cache = {0: base}
    for i, current in enumerate(generic["history"], 1):
        chosen = current["selected"]
        if chosen not in cache:
            cache[chosen] = np.array(json.loads((folder / f"round-{chosen:02}.json").read_text())["oof"])
        check = e.compare(y, folds, cache[chosen], base, metric)
        choices.append(dict(budget=i, candidate=chosen, comparison=check,
                            selected=chosen if check["passes"] else 0))
    return dict(control=e.measure(y, base, metric), path=choices, generic=generic,
                control_hash=e.digest([label, base.tolist()]))


def refit(x, y, query, record, seed, choice):
    if not choice:
        return specialist(x, y, query)
    return e.predict(x, y, query, record["generic"]["history"][choice-1]["recipe"], seed)


def main():
    import pandas as pd
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--target", required=True)
    p.add_argument("--independent-rows", action="store_true", required=True)
    p.add_argument("--seed", type=int, default=173)
    p.add_argument("--budget", type=int, default=4)
    p.add_argument("--predict", type=Path)
    args = p.parse_args()
    df = pd.read_csv(args.fit)
    y = df.pop(args.target).to_numpy()
    if not np.array_equal(np.unique(y), [0, 1]):
        p.error("Use complete binary labels encoded as 0 and 1")
    x, y = df.to_numpy(dtype="f"), y.astype(int)
    r = study(x, y, args.folder, args.seed, args.budget, sha256(args.fit.read_bytes()).hexdigest())
    choice = r["path"][-1]
    if args.predict:
        query = pd.read_csv(args.predict)
        z = query.to_numpy(dtype="f")
        if not df.columns.equals(query.columns) or not np.isfinite(z).all():
            p.error("Expected the same finite columns in the same order")
        margin = refit(x, y, z, r, args.seed, choice["selected"])
        pd.DataFrame({"margin": margin, "prediction": (margin > 0).astype(int)}).to_csv(
            args.folder / f"waveform-{args.budget:02}.csv", mode="x", index=False)
    print(json.dumps(dict(development_control=r["control"], zero_means="levels_changes",
                          choice=choice, receipt=e.digest(r)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
