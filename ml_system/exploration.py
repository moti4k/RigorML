"""Fit-only investigation. Return diagnostics without disclosing row values."""
from hashlib import sha256
import math
import re

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def number(value):
    return round(float(value), 6) if pd.notna(value) and math.isfinite(value) else None


def time_key(series):
    keys = pd.to_numeric(series, errors="coerce")
    if keys.notna().all():
        if not np.isfinite(keys).all():
            raise ValueError("Invalid time key")
        return keys
    if keys.notna().any():
        raise ValueError("Mixed numeric and timestamp keys")
    return pd.to_datetime(series, format="mixed", utc=True, errors="raise")


def drift(x, other):
    """Describe marginal distance. No p-values or automatic correction."""
    out = {"missing_delta": number(other.isna().mean() - x.isna().mean())}
    a, b = x.dropna(), other.dropna()
    if not len(a) or not len(b):
        return out
    if pd.api.types.is_numeric_dtype(x):
        b = pd.to_numeric(b, errors="raise")
        out["ks"] = number(ks_2samp(a, b, method="asymp").statistic if min(len(a), len(b)) >= 3 else np.nan)
    else:
        p = a.astype(str).value_counts(normalize=True)
        q = b.astype(str).value_counts(normalize=True)
        out["total_variation"] = number(p.sub(q, fill_value=0).abs().sum() / 2)
        out["unseen_fraction"] = number(q.loc[~q.index.isin(p.index)].sum())
    return out


def describe(frame, target, *, task="classification", group=None, time=None, ids=(), reference=None):
    """All rows must belong to development. The optional contrast must be unlabeled."""
    keys = [k for k in (target, group, time, *ids) if k is not None]
    if (frame.columns.has_duplicates or len(set(keys)) != len(keys) or set(keys) - set(frame)
            or len(frame) < 4 or task not in ("classification", "regression")):
        raise ValueError("Check task, unique columns, distinct roles and at least four development rows")
    frame = frame.reset_index(drop=True)
    y = frame[target]
    if y.isna().any() or y.nunique() < 2:
        raise ValueError("Use fully labeled development data with at least two outcomes")
    if frame[keys].isna().any(axis=None):
        raise ValueError("Missing split key or identifier")
    if reference is not None:
        if (reference.empty or target in reference or reference.columns.has_duplicates
                or set(frame) - {target} != set(reference) or reference[keys[1:]].isna().any(axis=None)):
            raise ValueError("Use an unlabeled development contrast with matching input schema and complete keys")
        reference = reference.reset_index(drop=True)
    x = frame.drop(columns=keys)
    if not x.shape[1]:
        raise ValueError("Need a predictor outside target, group, time and IDs")
    blockers, cautions = [], []
    contrast = None
    chronology = {}
    if time:
        t = time_key(frame[time])
        if t.nunique() < 2:
            raise ValueError("Need at least two distinct times")
        chronology["time_points"] = int(t.nunique())
        chronology["repeated_timestamps"] = int(frame.duplicated([time] + ([group] if group else [])).sum())
        if reference is None:
            pivot = t.sort_values().iloc[min(len(t)-1, len(t)*4//5)]
            if pivot == t.min():
                pivot = t[t > pivot].min()
            contrast = x.loc[t < pivot], x.loc[t >= pivot]
        else:
            right = time_key(reference[time])
            if pd.api.types.is_numeric_dtype(t) != pd.api.types.is_numeric_dtype(right):
                raise ValueError("Different time units")
            if right.min() <= t.max():
                blockers.append("Time boundary overlaps or runs backwards. Split at distinct event times.")
        if chronology["repeated_timestamps"]:
            cautions.append("Time ties within a series. Aggregate ties or specify a causal tie-breaker before lagging.")
    if reference is not None:
        contrast = x, reference[x.columns]
    groups = {}
    if group:
        sizes = frame.groupby(group, observed=True).size()
        groups.update(count=len(sizes), largest_share=number(sizes.max()/len(x)))
        if len(sizes) < 2 and not time:
            blockers.append("A group holdout needs multiple source groups.")
        if reference is not None:
            groups["overlap"] = int(reference.loc[reference[group].isin(frame[group]), group].nunique())
            if groups["overlap"] and not time:
                blockers.append("Declared group holdout contains known groups.")
    if ids and frame.duplicated(list(ids)).any():
        cautions.append("Declared identifier repeats. Determine whether it defines the split unit.")
    if ids and reference is not None and len(frame[list(ids)].merge(
            reference[list(ids)].drop_duplicates(), how="inner", on=list(ids))):
        blockers.append("An identifier crosses the declared boundary. Check for repeated examples.")
    hashes = pd.util.hash_pandas_object(x, index=False)
    copies = int(hashes.duplicated().sum())
    conflicts = int((y.groupby(hashes).nunique() > 1).sum())
    duplicates = {"excess_rows": copies, "conflicting_signatures": conflicts}
    if copies:
        cautions.append("Inspect repeated inputs and conflicting labels before defining independent units.")
    if reference is not None:
        overlap = pd.util.hash_pandas_object(reference[x.columns], index=False).isin(hashes)
        duplicates["matching_contrast_rows"] = int(overlap.sum())
        if overlap.any():
            cautions.append("Matching input signatures across slices. Determine whether these are independent.")
    target_report = {"distinct": int(y.nunique())}
    if task == "classification":
        freq = y.value_counts()
        freq = freq[freq > 0]
        target_report.update(min_class=int(freq.min()), largest_share=number(freq.max()/len(y)))
        if freq.min() < 3:
            cautions.append("Some classes have under three examples. Verify fold support.")
    else:
        y = pd.to_numeric(y, errors="raise")
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite target")
        target_report.update(quantiles=[number(q) for q in y.quantile([.05, .5, .95])])
        if time and not chronology["repeated_timestamps"]:
            order = t.sort_values().index
            ordered = y.loc[order]
            lag = ordered.groupby(frame.loc[order, group], observed=True).shift() if group else ordered.shift()
            if lag.notna().sum() >= 3 and lag.nunique() > 1 and ordered[lag.notna()].nunique() > 1:
                chronology["lag_one_correlation"] = number(ordered.corr(lag))
    profiles, copies_by_hash = {}, {}
    proxy = []
    for col in sorted(x):
        s = x[col]
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        n = s.nunique()
        rec = {"kind": "numeric" if numeric else "categorical", "unique": int(n),
               "missing": number(s.isna().mean())}
        profiles[col] = rec
        signature = sha256(pd.util.hash_pandas_object(s, index=False).values).digest()
        if signature in copies_by_hash and s.equals(x[copies_by_hash[signature]]):
            rec["copy_of"] = copies_by_hash[signature]
        else:
            copies_by_hash[signature] = col
        if n <= 1:
            rec["constant"] = True
        if n >= .95 * len(s) and (not numeric or re.search(r"(^id$|_id$|uuid|index|serial)", col, re.I)):
            rec["possible_id"] = True
        if n == y.nunique() and not s.isna().any():
            if (s.astype(str) == y.astype(str)).all():
                proxy.append(col)
            elif n <= len(s) // 3 and (y.groupby(s, observed=True).nunique() == 1).all():
                proxy.append(col)
        if numeric and n:
            valid = s.dropna().astype(float)
            if not np.isfinite(valid).all():
                blockers.append(f"Nonfinite input in {col}. Decide how to treat infinity.")
                continue
            q = valid.quantile([.05, .25, .5, .75, .95]).to_numpy()
            rec["quantiles"] = list(map(number, q))
            spread = q[3] - q[1]
            rec["tail_fraction"] = number(((valid < q[1]-1.5*spread) | (valid > q[3]+1.5*spread)).mean())
            if valid.max() != valid.min():
                rec["histogram"] = np.histogram(valid, bins=10)[0].tolist()
            if task == "regression" and n > 1 and len(valid) >= 4 and y.loc[valid.index].nunique() > 1:
                corr = valid.corr(y.loc[valid.index])
                rec["correlation"] = number(corr)
                if abs(corr) >= 1 - 1e-10 and col not in proxy:
                    proxy.append(col)
        elif not numeric and n:
            freq = s.value_counts()
            rec.update(singleton_fraction=number((freq == 1).sum() / len(x)),
                       top_counts=freq.head(8).astype(int).tolist(),
                       mean_characters=number(s.dropna().astype(str).str.len().mean()))
        if contrast:
            rec["drift"] = drift(contrast[0][col], contrast[1][col])
    if proxy:
        blockers.append("Possible target copy or reversible proxy. Verify availability and rerun after quarantine.")
    numeric_cols = [k for k, v in profiles.items() if v["kind"] == "numeric" and not v.get("constant")]
    # Bound quadratic correlation work. List the exact coverage in the report.
    subset = numeric_cols[:64]
    pairs = []
    if len(subset) >= 2:
        mat = x[subset].corr(min_periods=4)
        pairs = [(a, b, number(mat.loc[a, b])) for i, a in enumerate(subset)
                 for b in subset[:i] if abs(mat.loc[a, b]) >= .9]
        pairs.sort(key=lambda row: -abs(row[2]))
    drifted = [col for col, p in profiles.items()
               if max([abs(v) for v in p.get("drift", {}).values() if v is not None] or [0]) >= .2]
    if drifted:
        cautions.append("Large marginal differences. Check collection and label timing before any reweighting.")
    return dict(rows=len(x), columns=len(profiles), target=target_report, groups=groups, chronology=chronology,
                contrast_rows=[len(part) for part in contrast] if contrast else None,
                predictors=profiles, duplicate_inputs=duplicates, target_proxies=proxy,
                drift_flags=drifted, correlated_pairs=pairs[:25], pair_coverage=subset,
                warnings=cautions, blockers=blockers)
