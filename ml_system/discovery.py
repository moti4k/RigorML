"""Explore development features without consulting archives or previous runs.

Cheap diagnostics cover every predictor. The bounded probes below are diagnostics
on development data, never claims of improvement on a benchmark or at serving.
"""
from collections import Counter
from itertools import combinations
import math
import re

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .exploration import number, time_key
from .structure import correlation, distance_matrix

MAX_ROWS = 2048
MAX_CLASSES = 32
PAIR_COLUMNS = 14
DISTANCE_ROWS = 192
TEXT_COLUMNS = 6
TEXT_CHARS = 512
MAX_NOTES = 40


def _partition(frame, time, group, rng):
    """Use whole timestamps, and withhold the check entities when both keys are present."""
    if time:
        ticks = time_key(frame[time])
        if ticks.isna().any():
            raise ValueError("Invalid time key")
        units = pd.factorize(ticks, sort=True)[0]
    elif group:
        units = pd.factorize(frame[group])[0]
    else:
        units = np.arange(len(frame))
    keys = np.unique(units)
    if not time:
        rng.shuffle(keys)
    check = np.isin(units, keys[-max(1, len(keys) // 4):])
    fit = ~check
    if group and time:
        fit &= ~frame[group].isin(frame.loc[check, group]).to_numpy()
    a, b = np.flatnonzero(fit), np.flatnonzero(check)

    def sample(rows, cap):
        return rows if len(rows) <= cap else np.sort(rng.choice(rows, cap, replace=False))

    return a, b, sample(a, 3 * MAX_ROWS // 4), sample(b, MAX_ROWS // 4)


def _values(s):
    """Scale before products to keep extreme finite magnitudes from overflowing."""
    z = s.to_numpy(dtype=float, na_value=np.nan, copy=True)
    bad = np.isinf(z)
    z[bad] = np.nan
    scale = np.max(np.abs(z), initial=0., where=np.isfinite(z))
    return z / (scale or 1.), int(bad.sum())


def _response(series, task, sample):
    if task == "regression":
        y, invalid = _values(pd.to_numeric(series, errors="raise"))
        if invalid or not np.isfinite(y).all() or np.unique(y).size < 2:
            raise ValueError("Require a finite, varying regression target")
        return y[sample, None]
    if pd.api.types.is_numeric_dtype(series) and not np.isfinite(series).all():
        raise ValueError("Require finite class labels")
    codes, levels = pd.factorize(series)
    if len(levels) > MAX_CLASSES:
        return None
    if len(levels) == 2:
        return codes[sample, None].astype(float)
    # One-hot targets keep the diagnostic invariant to arbitrary class order.
    return np.eye(len(levels))[codes[sample]]


def _feature(sampled, kind):
    if kind == "text":
        return sampled.astype("string").str.len().to_numpy(dtype=float, na_value=np.nan)
    if kind == "numeric":
        return _values(sampled)[0]
    return pd.factorize(sampled)[0]


def _bins(values, train, numeric):
    """Choose cuts or frequent levels using the fit slice alone. Reserve 0 for missing."""
    fit = values[:train]
    if numeric:
        observed = fit[np.isfinite(fit)]
        if not len(observed):
            return np.isfinite(values).astype(int)
        cuts = np.unique(np.quantile(observed, np.arange(1, 8) / 8))
        cuts = cuts[cuts < observed.max()]
        return np.where(np.isfinite(values), np.searchsorted(cuts, values, side="left") + 1, 0)
    frequent = [k for k, _ in Counter(fit[fit >= 0]).most_common(12)]
    return np.select([values == -1, *(values == k for k in frequent)],
                     [0, *range(2, 2 + len(frequent))], default=1)


def _predict(codes, y, train):
    """Smoothed cell means or probabilities, using the global mean for unseen cells."""
    _, idx = np.unique(codes, return_inverse=True)
    total = np.zeros((int(idx.max()) + 1, y.shape[1]))
    np.add.at(total, idx[:train], y[:train])
    count = np.bincount(idx[:train], minlength=len(total))[:, None]
    means = (total + 2 * y[:train].mean(axis=0)) / (count + 2)
    return means[idx[train:]]


def _loss(y, prediction):
    return float(np.mean(np.sum((y - prediction) ** 2, axis=1)))


def _gain(base, candidate):
    return number(1 - candidate / base) if base > 1e-14 else None


def _corr(values, y):
    valid = np.isfinite(values)
    if valid.sum() < 4 or y is None or y.shape[1] != 1:
        return None
    return number(correlation(values[valid], y[valid, 0]))


def _linear_loss(values, y, train):
    """Measure a fit-only linear control for the nonlinear binning probe."""
    x = values.copy()
    fit = x[:train]
    valid = np.isfinite(fit)
    mean = fit[valid].mean() if valid.any() else 0.
    x[~np.isfinite(x)] = mean
    x -= mean
    denom = fit @ fit
    base = y[:train].mean(axis=0)
    slope = (fit @ (y[:train] - base)) / denom if denom > 1e-14 else 0.
    return _loss(y[train:], base + x[train:, None] * slope)


def _profile_column(s, target, target_unique, sample, train, y, base, note):
    """No level names, text contents, example rows or class labels leave this function."""
    numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    missing = s.isna().to_numpy(copy=True)
    unique = int(s.nunique())
    record = dict(kind="numeric" if numeric else "categorical", unique=unique, flags=[])
    if numeric:
        data = s.to_numpy(dtype=float, na_value=np.nan)
        invalid = int(np.isinf(data).sum())
        missing |= ~np.isfinite(data)
        if invalid:
            record["unique"] = unique = int(s[~missing].nunique())
            record["nonfinite"] = invalid
            record["flags"].append("nonfinite")
            note("nonfinite", [s.name], f"{s.name} contains {invalid} infinite values.",
                 "Compare fold-local treatment of invalid values with dropping this input.")
    else:
        sampled = s.iloc[sample]
        strings = sampled.dropna().astype(str)
        chars = strings.str.len()
        words = strings.str.count(r"\S+")
        record.update(mean_length=number(chars.mean()), mean_words=number(words.mean()))
        if len(chars) and (chars.median() >= 48 or words.median() >= 4):
            record["kind"] = "text"
    values = _feature(s.iloc[sample], record["kind"])
    record["missing"] = int(missing.sum())
    if unique <= 1:
        record["flags"].append("constant")
        note("constant", [s.name], f"{s.name} has {unique} observed values.",
             "Remove the constant input and test its missingness indicator separately.")
    if (unique >= .95 * len(s) and record["kind"] != "text"
            and (not numeric or re.search(r"(^id$|_id$|uuid|serial|index)", s.name, re.I))):
        record["flags"].append("possible_identifier")
        note("possible_identifier", [s.name], f"{s.name} is almost unique.",
             "Drop this input and hold out the unit it identifies.")
    # A perfect mapping from low-cardinality states is a warning, not proof of leakage.
    if not missing.any() and unique > 1:
        proxy = (unique <= len(s) // 3 and target.groupby(s, observed=True, sort=False).nunique().max() == 1)
        if not proxy and unique == target_unique:
            proxy = s.equals(target) or (not numeric and s.astype(str).equals(target.astype(str)))
        if numeric and y is not None and y.shape[1] == 1:
            proxy |= abs(_corr(values, y) or 0.) > .99999
        if proxy:
            record["flags"].append("target_proxy")
            note("target_proxy", [s.name], f"{s.name} may encode the target.",
                 "Quarantine this input and verify its release time before comparing models with and without it.")
    continuous = record["kind"] != "categorical"
    if numeric:
        observed = values[np.isfinite(values)]
        if len(observed) >= 16:
            low, high = np.quantile(observed, [.25, .75])
            spread = high - low
            unusual = (observed < low - 3 * spread) | (observed > high + 3 * spread)
            record["tail_fraction"] = number(unusual.mean()) if spread > 0 else None
            if spread > 0 and unusual.mean() > .02:
                record["flags"].append("heavy_tails")
                note("heavy_tails", [s.name], f"{s.name} has frequent extremes beyond the outer IQR fences.",
                     "Compare robust scaling or a monotone compression with unchanged values.")
    codes = _bins(values, train, continuous)
    if train and train < len(sample):
        a, b = codes[:train], codes[train:]
        p = np.bincount(a, minlength=14) / len(a)
        q = np.bincount(b, minlength=14) / len(b)
        shift = float(np.abs(p - q).sum() / 2)
        absent = missing[sample]
        delta = float(absent[train:].mean() - absent[:train].mean())
        record.update(total_variation=number(shift), missing_delta=number(delta))
        if not continuous:
            new = (values[train:] >= 0) & ~np.isin(values[train:], values[:train])
            record["unseen_fraction"] = number(new.mean())
        if shift >= .25 or abs(delta) >= .2:
            record["flags"].append("shift")
            note("shift", [s.name], f"{s.name} changes between development slices (distance {shift:.2f}).",
                 "Compare performance across slices with this input removed, preserving group and time boundaries.")
    if continuous and y is not None:
        record["pearson"] = _corr(values, y)
    if base is None:
        return record
    binned = _loss(y[train:], _predict(codes, y, train))
    record["bin_gain"] = _gain(base, binned)
    if missing.any() and not missing.all():
        gain = _gain(base, _loss(y[train:], _predict(missing[sample], y, train)))
        record["missing_gain"] = gain
        if gain is not None and gain > .05:
            record["flags"].append("informative_missingness")
            note("informative_missingness", [s.name], f"Missingness alone predicts part of the target in {s.name}.",
                 "Keep the same imputation and compare adding one missingness flag.")
    if continuous and unique > 2:
        line = _linear_loss(values, y, train)
        record["linear_gain"] = _gain(base, line)
        r = record["pearson"]
        if ((r is None or abs(r) < .35) and (record["bin_gain"] or 0.) > .08
                and (line - binned) > .08 * base):
            record["flags"].append("nonlinear")
            note("nonlinear", [s.name], f"Bins of {s.name} improve on a linear fit in the development check.",
                 "Compare a linear term with a fold-local spline on the same features and split.")
        left, right = _corr(values[:train], y[:train]), _corr(values[train:], y[train:])
        if left is not None and right is not None and min(left, right) < -.2 and max(left, right) > .2:
            record["flags"].append("sign_reversal")
            note("sign_reversal", [s.name], f"The direction of association reverses for {s.name}.",
                 "Compare a shared slope with separate slopes under an observable regime indicator.")
    return record


def _text_gain(sampled, y, train, base, task):
    """Compare bounded lexical information with the same check as the length-only screen."""
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.linear_model import Ridge

    text = sampled.astype("string").fillna("").str.slice(0, TEXT_CHARS)
    x = HashingVectorizer(n_features=2048, alternate_sign=False).transform(text)
    model = Ridge(alpha=2., solver="lsqr", max_iter=20).fit(x[:train], y[:train])
    prediction = model.predict(x[train:]).reshape(-1, y.shape[1])
    if task == "classification":
        prediction = prediction.clip(0, 1)
        if y.shape[1] > 1:
            total = prediction.sum(axis=1, keepdims=True)
            prediction = np.where(total > 0, prediction / np.maximum(total, 1e-14), y[:train].mean(axis=0))
    return _gain(base, _loss(y[train:], prediction))


def _geometry(values, columns, y, train, note, rng):
    usable = [k for k in values if columns[k]["kind"] == "numeric"]
    if not usable or train < 2:
        return None
    x = np.column_stack([values[k] for k in usable])
    for j in range(x.shape[1]):
        observed = x[:train, j][np.isfinite(x[:train, j])]
        x[~np.isfinite(x[:, j]), j] = np.median(observed) if len(observed) else 0.
    x -= x[:train].mean(axis=0)
    std = x[:train].std(axis=0)
    x /= np.where(std > 1e-12, std, 1)
    singular = np.linalg.svd(x[:train], compute_uv=False)
    power = singular ** 2
    if not power.sum():
        return None
    p = power[power > 0] / power.sum()
    effective = float(np.exp(-(p * np.log(p)).sum()))
    result = dict(columns=usable, effective_rank=number(effective), leading_share=number(p.max()))
    if effective < .6 * len(usable):
        note("redundancy", usable, f"Effective rank is {effective:.1f} across {len(usable)} sampled inputs.",
             "Compare raw inputs with a projection fitted only inside each training fold.")
    if y is not None and y.shape[1] == 1:
        n = min(train, DISTANCE_ROWS)
        rows = rng.choice(train, n, replace=False)
        dy = distance_matrix(y[rows, 0])
        for j, k in enumerate(usable):
            dx = distance_matrix(x[rows, j])
            columns[k]["distance_correlation"] = number(np.sqrt(np.clip((dx * dy).sum(), 0, 1)))
        result["distance_rows"] = n
    return result


def _interactions(codes, y, train, base, note):
    if base is None:
        return []
    singles = {name: _predict(z, y, train) for name, z in codes.items()}
    center = y[:train].mean(axis=0)
    output = []
    for a, b in combinations(codes, 2):
        additive = singles[a] + singles[b] - center
        pair = _predict(codes[a] * 16 + codes[b], y, train)
        controls = {"without_left": singles[b], "without_right": singles[a], "additive": additive}
        losses = {k: _loss(y[train:], p) for k, p in controls.items()}
        joint = _loss(y[train:], pair)
        gain = _gain(min([base, *losses.values()]), joint)
        if gain is not None and gain > .08:
            output.append(dict(columns=[a, b], relative_gain=gain, joint_loss=number(joint),
                               control_losses={k: number(v) for k, v in losses.items()}))
    output.sort(key=lambda hit: -hit["relative_gain"])
    for row in output[:5]:
        a, b = row["columns"]
        note("interaction", [a, b], f"Joint bins of {a} and {b} beat both single terms and the additive control.",
             "Compare the joint term with an additive fit, then remove each input separately on fresh folds.")
    return output


def analyze(frame, *, target, metric, task, time=None, group=None, seed=42):
    """Describe only the supplied development frame. Never pass confirmation or test rows.

    The check slice is part of development. Multiple exploratory comparisons on it
    require a fresh, independent confirmation before making a performance claim.
    """
    if not isinstance(frame, pd.DataFrame) or len(frame) < 4 or frame.columns.has_duplicates:
        raise ValueError("Require a development frame with unique columns and at least four rows")
    roles = [k for k in (target, time, group) if k is not None]
    if (not all(isinstance(k, str) and k for k in frame) or not isinstance(metric, str)
            or not metric.strip() or task not in ("classification", "regression")
            or target is None or len(set(roles)) != len(roles) or set(roles) - set(frame)
            or len(roles) == len(frame.columns) or type(seed) is not int or seed < 0):
        raise ValueError("Check task, metric, seed, distinct roles and predictor names")
    target_values = frame[target]
    target_unique = int(target_values.nunique())
    if frame[roles].isna().any(axis=None) or target_unique < 2:
        raise ValueError("Supply complete split keys and a varying, observed development target")
    rng = np.random.default_rng(seed)
    fit, check, a, b = _partition(frame, time, group, rng)
    split = "time_group" if time and group else "time" if time else "group" if group else "iid"
    sample = np.concatenate((a, b))
    y = _response(target_values, task, sample)
    base = None
    if y is not None and len(a) >= 12 and len(b) >= 4:
        raw = _loss(y[len(a):], y[:len(a)].mean(axis=0))
        if raw > 1e-14 and np.any(y[:len(a)].std(axis=0) > 0):
            base = raw
    notes = []

    def note(kind, columns, summary, ablation):
        notes.append(dict(kind=kind, columns=columns, summary=summary, ablation=ablation))

    names = sorted(set(frame.columns) - set(roles))
    units = dict(groups=int(frame[group].nunique()) if group else None,
                 timestamps=int(frame[time].nunique()) if time else None)
    if group:
        units["largest_group_share"] = number(frame[group].value_counts().max() / len(frame))
        units["groups_in_both_slices"] = int(frame[group].iloc[check].isin(frame[group].iloc[fit]).sum())
    if time:
        keys = [time, group] if group else [time]
        units["tied_events"] = int(frame.duplicated(subset=keys).sum())
        if units["tied_events"]:
            note("tied_events", keys, "Some events share a clock value within the same series.",
                 "Check simultaneous availability before using within-timestamp ordering.")
    response = dict(distinct=target_unique)
    if task == "classification":
        counts = target_values.value_counts()
        response.update(smallest_class=int(counts[counts > 0].min()),
                        largest_share=number(counts.max() / len(frame)))
        if response["smallest_class"] < 4 or response["largest_share"] > .9:
            note("imbalance", [], "Some classes are rare in development.",
                 "Measure per-class performance and compare class weighting on the same independent units.")
    if base is None:
        note("limited_support", [], "The development split lacks support for a bounded predictive check.",
             "Review the split, independent units, outcome support and class count before fitting.")
    columns, signatures = {}, {}
    # Stream column hashes into a row signature without copying a wide input table.
    sig = np.zeros(len(frame), dtype=np.uint64)
    candidates, texts = [], []
    traits = {"supervised-" + task, "tabular-input"}
    if time:
        traits.add("time-order")
    if group:
        traits.add("repeated-entities")
    with threadpool_limits(limits=1):
        for name in names:
            s = frame[name]
            record = _profile_column(s, target_values, target_unique, sample, len(a), y, base, note)
            h = pd.util.hash_pandas_object(s, index=False).to_numpy()
            sig *= np.uint64(1000003)
            sig ^= h
            key = hash(h.tobytes())
            prior = signatures.setdefault(key, name)
            if prior != name and s.equals(frame[prior]):
                record["copy_of"] = prior
                record["flags"].append("copy")
                note("copy", [prior, name], f"{name} duplicates {prior}.",
                     "Drop the redundant copy and check that predictions stay unchanged.")
            blocked = {"constant", "possible_identifier", "target_proxy", "copy"}
            if blocked.isdisjoint(record["flags"]):
                candidates.append(name)
                if record["kind"] == "text":
                    texts.append(name)
            columns[name] = record
            if record["kind"] == "text":
                traits.add("text-input")
            elif record["kind"] == "categorical":
                traits.add("categorical-input")
                if record["unique"] >= 32:
                    traits.add("high-cardinality-input")
            else:
                traits.add("numeric-input")
            if record["missing"]:
                traits.add("missing-fields")
        rank = sorted(candidates, key=lambda k: -(columns[k].get("bin_gain") or 0.))
        if len(rank) > PAIR_COLUMNS:
            # Mix strong marginal screens with a uniform sample for pure interactions.
            top = PAIR_COLUMNS // 2
            rank = rank[:top] + rng.choice(rank[top:], PAIR_COLUMNS - top, replace=False).tolist()
        codes, values = {}, {}
        for name in rank:
            kind = columns[name]["kind"]
            values[name] = _feature(frame[name].iloc[sample], kind)
            codes[name] = _bins(values[name], len(a), kind != "categorical")
        geometry = _geometry(values, columns, y, len(a), note, rng)
        interactions = _interactions(codes, y, len(a), base, note)
        lexical = rng.choice(texts, min(len(texts), TEXT_COLUMNS), replace=False).tolist() if base else []
        for name in lexical:
            gain = _text_gain(frame[name].iloc[sample], y, len(a), base, task)
            columns[name]["lexical_gain"] = gain
            if gain > max(0., columns[name]["bin_gain"]) + .08:
                columns[name]["flags"].append("lexical_signal")
                note("lexical_signal", [name], f"Words in {name} improve on document length alone.",
                     "Compare word and character features with a length-only model on new documents.")
    sig = pd.Series(sig, index=frame.index)
    duplicates = dict(excess_rows=int(sig.duplicated().sum()),
                      conflicting_signatures=int((target_values.groupby(sig, sort=False).nunique() > 1).sum()),
                      check_rows_seen_in_fit=int(sig.iloc[check].isin(sig.iloc[fit]).sum()))
    if duplicates["excess_rows"]:
        note("duplicates", [], f"{duplicates['excess_rows']} rows repeat a predictor signature.",
             "Check source identity and compare with a split that keeps repeated entities together.")
    for item in notes:
        if item["kind"] in {"shift", "sign_reversal", "nonlinear", "interaction", "redundancy"}:
            traits.add(item["kind"].replace("_", "-"))
    if duplicates["excess_rows"]:
        traits.add("repeated-inputs")
    priorities = ["target_proxy", "nonfinite", "limited_support", "duplicates", "interaction",
                  "nonlinear", "sign_reversal", "lexical_signal", "informative_missingness", "shift"]
    notes.sort(key=lambda row: priorities.index(row["kind"]) if row["kind"] in priorities else len(priorities))
    notes.append(dict(kind="coverage", columns=[], summary=f"Screened all {len(names)} development inputs.",
                      ablation="Check untested pairs in a separate development pass if the budget permits."))
    coverage = dict(screened_columns=len(names), sampled_rows=len(sample), fit_rows=len(a), check_rows=len(b),
                    fit_population=len(fit), check_population=len(check), purged_rows=len(frame) - len(fit) - len(check),
                    pair_columns=rank, pairs_checked=math.comb(len(rank), 2) if base is not None else 0,
                    possible_pairs=math.comb(len(candidates), 2), observations_omitted=max(0, len(notes) - MAX_NOTES),
                    lexical_columns=lexical, eligible_text_columns=len(texts), text_column_limit=TEXT_COLUMNS,
                    text_character_limit=TEXT_CHARS, response_limit=MAX_CLASSES, row_limit=MAX_ROWS,
                    pair_column_limit=PAIR_COLUMNS)
    return dict(scope="development_only", task=task, metric=metric, rows=len(frame), split=split,
                traits=sorted(traits), observations=notes[:MAX_NOTES], columns=columns, duplicates=duplicates,
                coverage=coverage, geometry=geometry, interactions=interactions, units=units, response=response,
                probe=dict(loss="scaled_squared_error" if task == "regression" else "brier",
                           baseline=number(base), eligible=base is not None,
                           caution="Exploratory only. Recheck on fresh units with the actual metric and input timing."))
