"""Paired, sequence-level analysis for the frozen Connectome pilot. NumPy only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def moments(y, p, mask):
    """One sufficient-statistic vector per sequence and target, with no row resampling."""
    if y.shape != p.shape or y.ndim != 3 or y.shape[-1] != 2 or mask.shape != y.shape[:2]:
        raise ValueError("Invalid prediction shape")
    if mask.dtype != bool or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("Invalid mask or predictions")
    stats = []
    for a, b, use in zip(y, p, mask, strict=True):
        t = np.clip(a[use].astype(np.float32), -2, 2).astype(float)
        q = np.clip(b[use].astype(np.float32), -2, 2).astype(float)
        w = np.abs(t)
        stats.append(np.stack([v.sum(axis=0) for v in (w, w*t, w*q, w*t*t, w*q*q, w*t*q)]))
    return np.array(stats)


def correlation(total):
    w, y, p, yy, pp, yp = np.moveaxis(total, -2, 0)
    z = np.where(w < 1e-8, 1., w)
    vy = np.maximum(yy/z-(y/z)**2, 0)
    vp = np.maximum(pp/z-(p/z)**2, 0)
    ok = (w >= 1e-8) & (vy > 1e-16) & (vp > 1e-16)
    rho = np.divide(yp/z-y*p/z**2, np.sqrt(vy*vp), out=np.zeros_like(z), where=ok)
    return np.clip(rho, -1, 1)


def wp(stats):
    r = correlation(stats.sum(axis=0))
    return dict(wp=float(r.mean()), targets=r.tolist())


def compare(stats, control, fold, draws=2000):
    if stats.shape != control.shape or len(stats) != len(fold):
        raise ValueError("Mismatch in paired samples")
    rng = np.random.default_rng(4113)
    weights = np.zeros((draws, len(fold)))
    for f in np.unique(fold):
        take = fold == f
        n = int(take.sum())
        weights[:, take] = rng.multinomial(n, [1/n]*n, size=draws)

    def evaluate(x):
        pool = (weights @ x.reshape(len(fold), -1)).reshape(draws, 6, 2)
        return correlation(pool).mean(axis=-1)

    delta = evaluate(stats) - evaluate(control)
    return dict(delta=wp(stats)["wp"]-wp(control)["wp"],
                interval=np.quantile(delta, [.025,.975]).tolist(), draws=draws,
                positive_fraction=float((delta > 0).mean()))


def check_split(rows, fold, previous):
    components = set()
    for role, count in (("train",96), ("valid",192), ("fit_train",192), ("fit_valid",64)):
        test = not role.startswith("fit_")
        if len(rows[role]) != count:
            raise ValueError("Incomplete panel")
        for r in rows[role]:
            key = tuple(r["component"])
            if (r["source"] != role.split("_")[-1] or (r["fold"] == fold) != test or
                    key in components or (test and key in previous)):
                raise ValueError("Mismatched or reused component")
            components.add(key)
            if test:
                previous.add(key)


def predictions(sub, source, plan):
    def array(arm, seed):
        return np.load(sub/f"{source}_{seed}_{arm}.npy", mmap_mode="r")
    seeds = plan["seeds"]
    raw = None
    for arm in plan["test"]:
        if arm.endswith("teacher"):
            raise ValueError("Teacher cannot enter scoring")
        p, q = (array(arm, seed) for seed in seeds)
        for key, arr in zip(seeds, [p, q], strict=True):
            yield f"{arm}/{key}", arr
        pool = (p+q)*.5
        yield arm, pool
        if arm == "raw":
            raw = pool
        else:
            yield f"raw+{arm}", (raw+pool)*.5


def grade(root, *, check_official=False):
    plan = read(root/"protocol.json")
    if plan["code"] != sha(Path(__file__).with_name("connectome_panel.py")):
        raise ValueError("Panel code mismatch")
    if plan["folds"] != [0,1] or plan["seeds"] != [113,419]:
        raise ValueError("Unexpected fold or seed")
    results = dict(protocol=plan, splits=[], receipts={}, timings=0., files={}, panels={})
    previous = set()
    for fold in plan["folds"]:
        sub = root/f"f{fold}"
        split = read(sub/"split.json")
        check_split(split, fold, previous)
        results["splits"].append(sha(sub/"split.json"))
        for seed in plan["seeds"]:
            for arm in plan["arms"]:
                path = sub/f"{seed}_{arm}.json"
                info = read(path)
                if info["weights"] != sha(path.with_suffix(".pt")) or info["updates"] != 480:
                    raise ValueError("Incomplete training or changed weights")
                results["receipts"][f"{fold}/{seed}/{arm}"] = info["weights"]
                results["timings"] += info["seconds"]
        for path in sorted(sub.glob("*.np*")):
            results["files"][str(path.relative_to(root))] = sha(path)
    for source in ("valid", "train"):
        pooled, groups, regimes, counts = {}, [], [], {}
        official = []
        for fold in plan["folds"]:
            sub = root/f"f{fold}"
            records = read(sub/"split.json")[source]
            regimes.extend(r["regime"] for r in records)
            groups.extend([fold]*len(records))
            with np.load(sub/f"{source}_truth.npz") as data:
                y, mask = data["y"], data["mask"]
            if y.shape != (len(records),20000,2) or mask[:,:99].any():
                raise ValueError("Invalid sequence or warmup")
            need = np.broadcast_to(np.arange(20000) >= 99, mask.shape)
            masks = {f"all_{source}":need}
            if source == "valid":
                masks.update(scored_valid=mask, unscored_valid=need & ~mask)
            for name, select in masks.items():
                counts[name] = counts.get(name,0) + int(select.sum())
            for key, pred in predictions(sub, source, plan):
                if check_official and source == "valid" and key in ("raw","causal_student","future_student"):
                    official.append((key, y[mask], pred[mask]))
                for name, select in masks.items():
                    pooled.setdefault(name,{}).setdefault(key,[]).append(moments(y,pred,select))
        folds = np.array(groups)
        for name, models in pooled.items():
            arrays = {key:np.concatenate(values) for key,values in models.items()}
            scores = {key:wp(a) for key,a in arrays.items()}
            results["panels"][name] = dict(rows=counts[name], sequences=len(groups), models=scores)
            if name != "scored_valid":
                continue
            if check_official:
                from utils import weighted_pearson
                errors = []
                for key in {x[0] for x in official}:
                    y0, p0 = [np.concatenate([x[i] for x in official if x[0]==key]) for i in (1,2)]
                    errors.extend(abs(weighted_pearson(y0[:,k],p0[:,k])-scores[key]["targets"][k]) for k in range(2))
                results["official_max_error"] = float(max(errors))
                if max(errors) > 1e-9:
                    raise ValueError("Disagreement with the official evaluator")
            results["slices"] = {
                f"{kind}{v}":{key:wp(arr[g==v]) for key,arr in arrays.items()}
                for kind,g in (("fold",folds), ("regime",np.array(regimes))) for v in np.unique(g)
            }
            results["primary"] = compare(arrays["future_student"], arrays["causal_student"], folds)
            results["versus_raw"] = {key:compare(arr,arrays["raw"],folds) for key,arr in arrays.items()
                                      if key != "raw" and "/" not in key}
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--check-official", action="store_true", help="Import weighted_pearson from trusted starterpack utils")
    args = cli.parse_args()
    report = grade(args.panel, check_official=args.check_official)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
