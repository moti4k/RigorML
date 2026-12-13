"""C86. Blind menu selection and cached evaluation on ten public development datasets."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from ml_system import exploration, investigate
from ml_system.race import estimator
from ml_system.campaign import briefing, ideas

ROOT = Path(__file__).parent
CASES = json.loads((ROOT / "planning-c86-data.json").read_text())
ARMS = ["plain", "c83", "c85"]
SEEDS = [271, 811]
MENU = dict(A="logistic C=0.1", B="logistic C=1 with all standardized pair products",
            C="RBF SVM C=3 and gamma=scale", D="distance weighted 11 neighbors",
            E="64 extremely randomized trees, min leaf 2",
            F="histogram gradient boosting depth limited by 15 leaves, 60 iterations")
FIELDS = {188: "Abbrev", 458: "BookID"}
DESCRIPTIONS = [
    "Classify the direction of a mechanical balance from paired loads and distances.",
    "Recognize handwritten symbols from Fourier descriptors.",
    "Recognize characters from low resolution spatial pixel counts.",
    "Classify silhouettes using geometric attributes.",
    "Predict utility grades from field measurements and categories at new sites.",
    "Attribute works to writers from word counts with entire books held out.",
    "Detect a binary class from image wavelet summaries.",
    "Classify short speech sounds from spectral features.",
    "Predict a multiclass solver outcome from problem statistics.",
    "Classify industrial surface faults from shape and brightness statistics.",
]


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def data(base, item, fetch=False):
    key = item["id"]
    path = base / f"{key}.pq"
    if fetch and not path.exists():
        with urlopen(item["url"], timeout=45) as response:
            payload = response.read(10_000_000)
        if sha256(payload).hexdigest() != item["sha256"]:
            raise ValueError(f"Unverified file {key}")
        path.write_bytes(payload)
    if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Source digest mismatch for {key}")
    d = pd.read_parquet(path).dropna(subset=[item["target"]]).reset_index(drop=True)
    y = pd.factorize(d.pop(item["target"]), sort=True)[0]
    group = d.pop(FIELDS[key]) if key in FIELDS else None
    d = d.drop(columns=item["ignored"])
    d.columns = [f"f{i}" for i in range(len(d.columns))]
    for col in d.select_dtypes(exclude=np.number):
        d[col] = d[col].astype(object)
    # First merge equal predictor vectors. If two declared groups intersect, unite them.
    signatures = pd.util.hash_pandas_object(d, index=False)
    units = pd.factorize(group if group is not None else signatures)[0]
    if min(units) < 0:
        raise ValueError("Missing split unit")
    if group is not None:
        for _, idx in signatures[signatures.duplicated(keep=False)].groupby(signatures).groups.items():
            same = np.unique(units[idx])
            units[np.isin(units, same)] = same.min()
    return d, y, units


def split(x, y, groups, seed):
    classes = set(y)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for dev, hold in outer.split(x, y, groups):
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + 1)
        inner = list(splitter.split(x.iloc[dev], y[dev], groups[dev]))
        if not all(set(y[dev][a]) == classes for a, _ in inner):
            continue
        if not set(groups[dev]).isdisjoint(groups[hold]) or not all(
                set(groups[dev][a]).isdisjoint(groups[dev][b]) for a, b in inner):
            raise ValueError("Split unit crossed a boundary")
        return dev, hold, inner
    raise ValueError("No compatible split")


def prior_brief(text, exclude):
    # The frozen C83 recipe reads only the two pre-C85 catalogues.
    first, _ = ideas.load_catalog(ideas.CATALOG)
    second, _ = ideas.load_catalog(briefing.ADDITIONS)
    candidates = briefing.search(first + second, text, ["supervised-classification", "tabular-input"],
                                 [], "all", 2, exclude)
    return [{"idea": item["mechanism"], "test": item["experiment"], "needs": item["unverified_capabilities"]}
            for item in candidates["ready"] + candidates["needs_data"]]


def packet(i, d, y, units):
    item = CASES[i]
    group = "unit" if item["id"] in FIELDS else None
    text = DESCRIPTIONS[i] + " Tabular classification. Maximize accuracy."
    exclude = [item["name"].lower().replace("_", "-")]
    common = dict(case=f"T{i+1:02d}", task=text, n=len(y), features=d.shape[1],
                  categorical=len(d.select_dtypes(exclude=np.number).columns), classes=len(set(y)),
                  split="Group identical inputs" + (" and declared sources" if group else ""))
    earlier = prior_brief(text, exclude)
    prior = investigate.research(text, "classification", "accuracy", group=group, exclude=exclude)
    raw = d.reset_index(drop=True).copy()
    if group:
        raw["unit"] = units
    raw["target"] = y
    profile = exploration.describe(raw, "target", group=group)
    if profile["blockers"]:
        raise ValueError(f"Review {i} before fitting. {profile['blockers']}")
    tests = investigate.tests(profile, "classification", "accuracy", group=group, k=8)
    cols = list(profile["predictors"].values())
    additions = dict(class_max=profile["target"]["largest_share"], min_class=profile["target"]["min_class"],
                     max_abs_pair_r=max([abs(r[2]) for r in profile["correlated_pairs"]] + [0]) or "under 0.9",
                     duplicates=profile["duplicate_inputs"], missing_columns=sum(bool(v["missing"]) for v in cols),
                     constant=sum(bool(v.get("constant")) for v in cols),
                     median_unique=float(np.median([v["unique"] for v in cols])),
                     tail_columns=sum(v.get("tail_fraction", 0) > .05 for v in cols),
                     checks=[v["change"] for v in tests],
                     study=prior["constraints"][1])
    return {"plain": common, "c83": {**common, "brief": earlier},
            "c85": {**common, "brief": earlier, "investigation": additions}}


def prepare(base, fetch=False):
    packets = {}
    splits = {}
    for seed in SEEDS:
        panels = []
        for i, d in enumerate(CASES):
            x, y, groups = data(base, d, fetch)
            dev, hold, inner = split(x, y, groups, seed)
            panels.append(packet(i, x.iloc[dev], y[dev], groups[dev]))
            splits[f"{seed}.{i}"] = digest([dev.tolist(), hold.tolist(), [[a.tolist(), b.tolist()] for a, b in inner]])
        for arm in ARMS:
            for reverse in (0, 1):
                keys = list(MENU)[::(-1 if reverse else 1)]
                message = ("Classification benchmark. Respond only with a JSON object mapping T01 through T10 "
                           "to two distinct uppercase candidate letters each, e.g. a two-character string. "
                           "No tools or file access. Independently choose two likely strongest additions to the fixed "
                           "standardized logistic regression C=1 baseline for each task. Maximize held accuracy. "
                           "All models use fold-local imputation, standardized numeric features and one-hot categoricals. "
                           "Three grouped inner folds select one of the three. The first letter has no priority. "
                           "Other methods mentioned in the input are context only. Menu in presentation order\n"
                           + json.dumps({k: MENU[k] for k in keys}) + "\n"
                           + json.dumps([p[arm] for p in panels], sort_keys=True))
                packets[f"{seed}-{arm}-{reverse}"] = message
    return dict(prompts=packets, splits=splits)


def check(packets, receipt):
    if set(receipt) != set(packets["prompts"]):
        raise ValueError("Missing decisions")
    for key, row in receipt.items():
        if row["hash"] != digest(packets["prompts"][key]) or set(row["votes"]) != {f"T{i+1:02d}" for i in range(10)}:
            raise ValueError("Changed prompts or missing tasks")
        for pair in row["votes"].values():
            if not isinstance(pair, str) or len(pair) != 2 or len(set(pair)) != 2 or set(pair) - MENU.keys():
                raise ValueError("Invalid choice")


def score_case(x, y, g, seed, votes):
    dev, hold, inner = split(x, y, g, seed)
    candidates = sorted(set("0" + "".join(votes.values())))
    oof = {}
    scored = {}
    for name in candidates:
        pred = np.full(len(dev), -1)
        pipeline = estimator(x.iloc[dev], name, seed)
        for train, val in inner:
            model = clone(pipeline).fit(x.iloc[dev[train]], y[dev[train]])
            pred[val] = model.predict(x.iloc[dev[val]])
        if np.any(pred < 0):
            raise ValueError("Incomplete OOF")
        oof[name] = float(accuracy_score(y[dev], pred))
    decisions = {arm: min("0" + pair, key=lambda a: (-oof[a], a)) for arm, pair in votes.items()}
    for name in sorted(set(decisions.values()) | set("0AB")):
        model = estimator(x.iloc[dev], name, seed).fit(x.iloc[dev], y[dev])
        pred = model.predict(x.iloc[hold])
        probabilities = model.predict_proba(x.iloc[hold])
        scored[name] = dict(accuracy=float(accuracy_score(y[hold], pred)),
                            log_loss=float(log_loss(y[hold], probabilities, labels=model.classes_)),
                            prediction_sha256=sha256(pred.astype("<i4").tobytes()).hexdigest())
    return dict(development=len(dev), held=len(hold), groups=len(set(g[hold])), oof=oof,
                choices=votes, winners=decisions, scores=scored, fits=3*len(oof)+len(scored),
                planning_fits=3*len(oof)+len(set(decisions.values())))


def evaluate(base, receipt, record):
    inputs = prepare(base)
    check(inputs, receipt)
    results = []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for i, item in enumerate(CASES):
                votes = {key.split("-", 1)[1]: row["votes"][f"T{i+1:02d}"]
                         for key, row in receipt.items() if key.startswith(f"{seed}-")}
                start = time.perf_counter()
                row = score_case(*data(base, item), seed, votes)
                results.append(dict(id=item["id"], seed=seed, **row))
                print(item["id"], seed, row["fits"], round(time.perf_counter() - start, 2), flush=True)
                record.write_text(json.dumps(dict(receipt=digest(receipt), splits=inputs["splits"],
                                                  results=results), indent=2) + "\n")


def report(rows):
    if Counter((r["id"], r["seed"]) for r in rows) != Counter((d["id"], s) for s in SEEDS for d in CASES):
        raise ValueError("Incomplete panel")
    def score(arm, metric="accuracy"):
        def get(r, key):
            return r["scores"][r["winners"][key] if key in r["winners"] else key][metric]
        return np.array([[[get(r, f"{arm}-{j}" if arm in ARMS else arm) for j in (0, 1)]
                          for r in rows if r["id"] == d["id"]] for d in CASES])
    rng = np.random.default_rng(86)
    draws = rng.integers(10, size=(20000, 10))
    comparisons = {}
    for a, b in [("c85", "plain"), ("c85", "c83"), ("c83", "plain"), ("A", "0"), ("B", "0")]:
        diff = score(a) - score(b)
        avg = diff.mean(axis=(1, 2))
        bounds = np.quantile(avg[draws].mean(axis=1), [.025, .975]).tolist()
        mean_by_order = diff.mean(axis=(0, 1)).tolist()
        comparisons[a + "-" + b] = dict(gain=float(avg.mean()), interval=bounds,
                                       by_order=mean_by_order, tasks=avg.tolist(),
                                       wins=int((avg > 1e-12).sum()), losses=int((avg < -1e-12).sum()),
                                       passes=bounds[0] > 0 and min(mean_by_order) >= 0)
    return dict(mean={arm: {k:float(score(arm, k).mean()) for k in ["accuracy","log_loss"]}
                      for arm in [*ARMS, "0", "A", "B"]}, comparisons=comparisons,
                promote=all(comparisons["c85-"+key]["passes"] for key in ["plain", "c83"]),
                planning_fits=sum(r["planning_fits"] for r in rows), fits=sum(r["fits"] for r in rows),
                logical_fits=len(rows)*6*10)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--votes", type=Path)
    cli.add_argument("--report", type=Path)
    args = cli.parse_args()
    args.base.mkdir(parents=True, exist_ok=True)
    if args.report:
        print(json.dumps(report(json.loads(args.report.read_bytes())["results"]), indent=2))
    elif args.votes:
        evaluate(args.base, json.loads(args.votes.read_bytes()), args.base / "results.json")
    else:
        packet_data = prepare(args.base, args.fetch)
        (args.base / "prompts.json.gz").write_bytes(gzip.compress(json.dumps(packet_data).encode(),mtime=0))
        print(digest(packet_data))
