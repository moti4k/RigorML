"""Fixed public classification study. The evaluation runner has no proposal API."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).with_name("priority")
CONFIG = json.loads((HERE / "protocol.json").read_text())
OPTIONS = {
    "linear": "standardized logistic regression, balanced class weights, C=1 (control)",
    "shrink": "standardized linear discriminant, automatic shrinkage, uniform priors",
    "radial": "standardized RBF SVC, balanced classes, C=3, gamma=scale, probability calibration",
    "near": "standardized distance weighted 7 nearest neighbors",
    "extra": "192 extremely randomized trees, balanced class weights",
    "forest": "192 random forest trees, balanced subsamples, leaf size 2",
    "boost": "balanced histogram gradient boosting, 80 iterations, 15 leaves, L2=1",
}


def save(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


def models(y, seed):
    return {
        "linear": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed),
        "shrink": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                             priors=np.full(len(np.unique(y)), 1/len(np.unique(y)))),
        "radial": SVC(C=3, probability=True, class_weight="balanced", random_state=seed),
        "near": KNeighborsClassifier(7, weights="distance", n_jobs=1),
        "extra": ExtraTreesClassifier(192, class_weight="balanced", n_jobs=1, random_state=seed),
        "forest": RandomForestClassifier(192, min_samples_leaf=2, class_weight="balanced_subsample",
                                         n_jobs=1, random_state=seed),
        "boost": HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, l2_regularization=1,
                                                 early_stopping=False, class_weight="balanced", random_state=seed),
    }


def split(name, raw):
    file = raw / (name + ".tsv.gz")
    if not file.exists():
        url = f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/{CONFIG['pmlb']}/datasets/{name}/{file.name}"
        with urlopen(url, timeout=60) as response:
            data = response.read(32 * 1024**2)
        if sha256(data).hexdigest() != CONFIG["sources"][name]:
            raise ValueError(f"{name} download changed")
        file.write_bytes(data)
    if sha256(file.read_bytes()).hexdigest() != CONFIG["sources"][name]:
        raise ValueError(f"{name} archive changed")
    df = pd.read_csv(file, sep="\t")
    x = df.drop(columns=["target", "phone number", "Text", "Counter"], errors="ignore")
    ix = np.flatnonzero(~x.duplicated())
    y = df.target.to_numpy()
    seed = CONFIG["split_seed"]
    if len(ix) > CONFIG["cap"]:
        ix, _ = train_test_split(ix, train_size=CONFIG["cap"], stratify=y[ix], random_state=seed)
    train, test = train_test_split(ix, test_size=.30, stratify=y[ix], random_state=seed)
    return x.iloc[train].to_numpy(float), y[train], x.iloc[test].to_numpy(float), y[test]


def profile(x, y):
    _, counts = np.unique(y, return_counts=True)
    dx = pd.DataFrame(x)
    frac = dx.nunique().le(12).mean()
    z = dx.fillna(dx.median()).fillna(0)
    correlations = z.corr().abs().fillna(0).to_numpy()
    np.fill_diagonal(correlations, 0)
    b = ((z.groupby(y).mean()-z.mean())**2).mul(counts, axis=0).sum(axis=0)
    eta = (b / ((z-z.mean())**2).sum()).fillna(0)
    return dict(n=len(x), p=x.shape[1], classes=len(counts), smallest_class=round(float(min(counts)/len(y)), 4),
                missing=round(float(dx.isna().mean().mean()), 4), low_cardinality=round(float(frac), 3),
                max_abs_corr=round(float(correlations.max()), 3), max_univariate_eta_squared=round(float(eta.max()), 3))


def paired(y, pred, control):
    change = (pred == y).astype(float)-(control == y)
    groups = [change[y == label] for label in np.unique(y)]
    if min(map(len, groups)) < 2:
        raise ValueError("Too few evaluation units")
    half = 1.96*np.sqrt(sum(np.var(g, ddof=1)/len(g) for g in groups))/len(groups)
    return dict(score=round(float(balanced_accuracy_score(y, pred)), 9),
                half_width=round(float(half), 9),
                prediction_sha256=sha256(json.dumps(pred.tolist()).encode()).hexdigest())


def run(job):
    name, raw, stage, choices = job
    x, y, xt, yt = split(name, raw)
    info = profile(x, y)
    if stage == "profiles":
        return info
    if choices and info != choices["profile"]:
        raise ValueError("Fit profile changed")
    keys = list(OPTIONS) if not choices else sorted(set(choices["picks"].values()))
    predictions = {}
    for key in keys:
        probs = []
        for seed in CONFIG["train_seeds"]:
            if key in OPTIONS:
                model = models(y, seed)[key]
                transforms = [StandardScaler()] if key in ("linear", "radial", "near", "shrink") else []
            else:
                from priority_original import original
                transforms, model = original(key, y, seed)
            fit = make_pipeline(SimpleImputer(strategy="median"), *transforms, clone(model)).fit(x, y)
            probs.append(fit.predict_proba(xt))
        predictions[key] = fit.classes_[np.mean(probs, axis=0).argmax(axis=1)]
    return dict(profile=info, evaluation_rows=len(yt),
                models={k: paired(yt, p, predictions["linear"]) for k, p in predictions.items()})


def main():
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["profiles", "development", "grade"])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.raw.mkdir(exist_ok=True, parents=True)
    if set(CONFIG["development"]) & set(CONFIG["evaluation"]):
        raise ValueError("Task reuse")
    names = CONFIG["development" if args.stage == "development" else "evaluation"]
    fixed = {}
    if args.stage == "grade":
        from priority_ballots import verify
        fixed = verify()
    jobs = [(name, args.raw, args.stage, fixed.get(name)) for name in names]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = dict(zip(names, pool.map(run, jobs), strict=True))
    save(args.out, result)


if __name__ == "__main__":
    main()
