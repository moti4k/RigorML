"""Development-only, bounded diagnostics. No feature or model is selected here."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from .exploration import time_key


def support(reference, observed, columns):
    """Count novel categorical states without disclosing their values or reading labels."""
    result = {}
    for c in columns:
        if c not in reference or c not in observed:
            raise ValueError(f"Missing support column {c}")
        a, b = reference[c], observed[c]
        unseen = ~b.isin(a.dropna()) & b.notna()
        if not a.isna().any():
            unseen |= b.isna()
        result[c] = dict(reference_states=int(a.nunique(dropna=False)), rows=len(b),
                         unseen_rows=int(unseen.sum()), unseen_fraction=float(unseen.mean()))
    return result


def distance_matrix(z):
    d = squareform(pdist(np.asarray(z, dtype=float).reshape(-1, 1)))
    d = d - d.mean(axis=0) - d.mean(axis=1)[:, None] + d.mean()
    return d / max(float(np.linalg.norm(d)), np.finfo(float).tiny)


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / norm) if norm > 0 else None


def analyze(frame, target, *, time=None, group=None, classification=False, seed=42):
    """Probe nonlinear associations and redundancy, keeping clocks and keys out of X."""
    if len(frame) < 8 or frame[target].isna().any() or frame[target].nunique() < 2:
        raise ValueError("Provide at least eight development rows with a varying, observed target")
    if len({v for v in (time, group, target) if v}) != sum(bool(v) for v in (time, group, target)):
        raise ValueError("Time, group and target must be separate")
    rng = np.random.default_rng(seed)
    df = frame.reset_index(drop=True)
    if time:
        ticks = time_key(df[time])
        if ticks.isna().any():
            raise ValueError("Missing clock")
        ordered = np.argsort(ticks.to_numpy(), kind="stable")
        df = df.iloc[ordered].reset_index(drop=True)
        units = pd.factorize(ticks.iloc[ordered])[0]
    elif group:
        units = pd.factorize(df[group])[0]
        if (units < 0).any():
            raise ValueError("Missing group")
    else:
        units = np.arange(len(df))
    ids = np.unique(units)
    if not time:
        rng.shuffle(ids)
    splits = [np.flatnonzero(np.isin(units, part)) for part in np.array_split(ids, 4) if len(part)]
    x = df.drop(columns=[c for c in (target, group, time) if c])
    if not len(x.columns):
        raise ValueError("No predictors")
    numeric = list(x.select_dtypes(include=np.number))
    used = numeric[:48]
    cat = [c for c in x if 1 < x[c].nunique(dropna=False) <= 64][:48]
    seen = (support(x.iloc[np.concatenate(splits[:-1])], x.iloc[splits[-1]], cat)
            if len(splits) >= 2 else {})
    signatures = pd.util.hash_pandas_object(x, index=False)
    report = dict(rows=len(df), split="time" if time else "group" if group else "iid",
                  unique_units=len(ids), chunks=list(map(len, splits)),
                  repeated_feature_rows=int(signatures.duplicated(keep=False).sum()),
                  repeated_across_last_chunk=(int(signatures.iloc[splits[-1]].isin(
                      signatures.iloc[np.concatenate(splits[:-1])]).sum()) if len(splits) > 1 else None),
                  numeric_total=len(numeric), numeric_used=used, state_columns=cat, state_shift=seen,
                  geometry=None, associations=[], limits=[
                      "These diagnostics use development rows only. Association can reverse in new regimes.",
                      "Distance correlations are descriptive, biased in small samples and unadjusted for search.",
                      "Repeated inputs can be legitimate. Verify identifiers, revisions and availability manually."])
    if not used:
        return report
    # Stable column cap and deterministic samples bound CPU and memory on wide and long data.
    sample = np.sort(rng.choice(len(x), min(2048, len(x)), replace=False))
    raw = x[used].iloc[sample].to_numpy(dtype=float, na_value=np.nan)
    raw[~np.isfinite(raw)] = np.nan
    center = pd.DataFrame(raw).median().fillna(0.).to_numpy()
    imputed = np.where(np.isnan(raw), center, raw)
    sd = imputed.std(axis=0)
    z = (imputed - imputed.mean(axis=0)) / np.where(sd > 0, sd, 1.)
    s = np.linalg.svd(z, compute_uv=False)
    power = s*s
    if power.sum() > 0:
        p = power[power > 0] / power.sum()
        report["geometry"] = dict(rows=len(z), columns=len(used), nonconstant=int((sd > 0).sum()),
                                  rank=int((s > s[0]*max(z.shape)*np.finfo(float).eps).sum()),
                                  effective_rank=float(np.exp(-(p*np.log(p)).sum())),
                                  leading_share=float(p.max()))
    if classification:
        labels, names = pd.factorize(df[target])
        if len(names) != 2:
            report["limits"].append("Continuous association measures omitted for unordered multiclass labels.")
            return report
        y = labels.astype(float)
    else:
        y = df[target].to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite target")
    idx = np.sort(rng.choice(len(sample), min(256, len(sample)), replace=False))
    b = distance_matrix(y[sample[idx]])
    report["association_rows"] = len(idx)
    for j, c in enumerate(used[:24]):
        if not sd[j]:
            continue
        a = distance_matrix(z[idx, j])
        dc = float(np.sqrt(np.clip((a*b).sum(), 0, 1)))
        r = correlation(z[idx, j], y[sample[idx]])
        parts = []
        for rows in splits:
            mask = np.isin(sample, rows)
            parts.append(correlation(z[mask, j], y[sample[mask]]) if mask.sum() >= 5 else None)
        flags = []
        if r is not None and abs(r) > .99999:
            flags.append("inspect_target_proxy")
        if r is not None and dc - abs(r) > .18:
            flags.append("inspect_nonlinearity")
        valid = [v for v in parts if v is not None]
        if valid and min(valid) < -.15 and max(valid) > .15:
            flags.append("inspect_sign_reversal")
        report["associations"].append(dict(column=c, pearson=r, distance_correlation=dc, chunks=parts, flags=flags))
    return report


def error_slices(frame, task, folds, prediction, labels):
    """Diagnose held development errors without touching the confirmation partition."""
    from .task import feature_frame
    rows = np.concatenate([val for _, val in folds])
    data = frame.iloc[rows]
    y = task.target_values(data)
    x = feature_frame(data, task)
    masks = {"missing_input": x.isna().any(axis=1).to_numpy(),
             "repeated_input": x.duplicated(keep=False).to_numpy()}
    if task.classification:
        col = np.searchsorted(labels, y)
        loss = -np.log(np.clip(prediction[np.arange(len(y)), col], 1e-15, 1))
        measure = "diagnostic_log_loss"
        masks["high_confidence"] = prediction.max(axis=1) >= .9
    else:
        if task.metric == "rmsle":
            loss = (np.log1p(y)-np.log1p(np.maximum(0, prediction)))**2
        elif task.metric == "log_rmse":
            loss = (np.log(y)-np.log(np.maximum(prediction, np.finfo(float).tiny)))**2
        else:
            loss = (y-prediction)**2
        measure = "squared_error_on_metric_scale"
        masks["large_prediction"] = np.abs(prediction) >= np.quantile(np.abs(prediction), .9)
    unseen = np.zeros(len(rows), dtype=bool)
    cursor = 0
    inputs = feature_frame(frame, task)
    for i, (tr, val) in enumerate(folds):
        mask = np.zeros(len(rows), dtype=bool)
        mask[cursor:cursor+len(val)] = True
        masks[f"fold_{i}"] = mask
        for c in inputs.columns[:48]:
            train = inputs[c].iloc[tr]
            if train.nunique(dropna=False) <= 64:
                unseen[cursor:cursor+len(val)] |= ~inputs[c].iloc[val].isin(train).to_numpy()
        cursor += len(val)
    masks["unseen_state"] = unseen
    total = float(loss.sum())
    summary = {}
    for key, mask in masks.items():
        summary[key] = dict(rows=int(mask.sum()), mean_loss=float(loss[mask].mean()) if mask.any() else None,
                            share=float(loss[mask].sum()/total) if total else None)
    return dict(rows=len(rows), metric=measure, mean_loss=float(loss.mean()), slices=summary,
                scope="Development-only slices can overlap. They do not replace the primary score.")
