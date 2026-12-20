"""Matched development experiments for fixed-origin series and tabular data."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ml_system.auto.blend_history import weights as blend_weights
from ml_system.auto.group_folds import balanced, row_hash

ENGINES = ("hist", "catboost", "lightgbm")


def predict(engine, train, y, test, *, classification=False, categorical=(), seed=83):
    """Use a fixed tree budget, no validation-set early stopping and a single worker."""
    opts = dict(learning_rate=0.07, random_state=seed)
    cats = list(categorical)
    if engine == "hist":
        kind = (
            HistGradientBoostingClassifier
            if classification
            else HistGradientBoostingRegressor
        )
        model = kind(
            max_iter=100,
            max_leaf_nodes=15,
            early_stopping=False,
            categorical_features=cats or None,
            **opts,
        )
        model.fit(train, y)
    elif engine == "ridge":
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=10),
        )
        model.fit(train, y)
    elif engine == "lightgbm":
        try:
            from lightgbm import LGBMClassifier, LGBMRegressor
        except ImportError as e:
            raise ValueError("Install the optional lightgbm dependency") from e

        if isinstance(train, np.ndarray):
            train, test = pd.DataFrame(train), pd.DataFrame(test)
            train.columns = test.columns = [f"f{i}" for i in range(train.shape[1])]
        kind = LGBMClassifier if classification else LGBMRegressor
        model = kind(
            n_estimators=100,
            num_leaves=15,
            n_jobs=1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
            **opts,
        )
        model.fit(train, y, categorical_feature=cats)
    elif engine in ("catboost", "catboost_onehot"):
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor
        except ImportError as e:
            raise ValueError("Install the optional catboost dependency") from e

        if engine == "catboost_onehot":
            opts["one_hot_max_size"] = 255
        kind = CatBoostClassifier if classification else CatBoostRegressor
        model = kind(
            iterations=100,
            depth=5,
            thread_count=1,
            allow_writing_files=False,
            verbose=False,
            **opts,
        )
        if cats:
            train, test = train.copy(), test.copy()
            for c in cats:
                train[c] = train[c].fillna(-1).astype(int).astype(str)
                test[c] = test[c].fillna(-1).astype(int).astype(str)
        model.fit(train, y, cat_features=cats)
    else:
        raise ValueError("Unknown estimator")
    if classification:
        if not np.array_equal(model.classes_, np.arange(len(np.unique(y)))):
            raise ValueError("Classes must be contiguous and encoded from zero")
        return model.predict_proba(test)
    return model.predict(test)


def _rows(y, origins, period, cycle, horizon, delay, *, lead_lags=False):
    """One training row per issue time and lead. No value at issue-delay or later."""
    lead = np.arange(horizon)
    ix = origins[:, None] + lead
    stop = origins - delay
    p = period
    width = max(1, p // 2)
    recent = stop[:, None] - np.arange(width, 0, -1)

    def anchor(indices):
        # Even with a reporting delay the latest seasonal match must be visible.
        skip = (horizon + delay - 1) // (p * cycle) + 1
        stack = np.stack([y[indices - p * cycle * k] for k in range(skip, skip + 3)])
        return stack

    def med(a):
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            return np.nanmedian(a, axis=0)

    seasonal = anchor(ix)
    base = med(seasonal)
    past = y[recent]
    errors = past - med(anchor(recent))
    sums = np.nansum(errors, axis=1)
    count = np.isfinite(errors).sum(axis=1)
    size = np.nansum(abs(errors), axis=1)
    shift = sums / np.maximum(count, 1)
    coherence = np.divide(abs(sums), size, out=np.zeros_like(sums), where=size > 0)
    last = y[stop - 1]
    fallback = np.where(np.isfinite(last), last, med(past.T))
    if np.any(~np.isfinite(base) & ~np.isfinite(fallback[:, None])):
        raise ValueError("No available seasonal or recent history at an origin")
    base = np.where(np.isfinite(base), base, fallback[:, None])
    # The latest legal daily match for lead j satisfies j - k*p < -delay.
    # A shared k protects the last lead but may discard a whole day for others.
    daily_skip = (
        (lead + delay) // p + 1 if lead_lags else (horizon + delay - 1) // p + 1
    )
    cols = [
        ix % p,
        (ix // p) % cycle,
        *seasonal,
        base,
        y[ix - daily_skip * p],
        y[ix - (daily_skip + 1) * p],
    ]
    for v in (last, med(past.T), shift, coherence, count):
        cols.append(np.broadcast_to(v[:, None], ix.shape))
    shape = base + shift[:, None]
    gated = base + (shift * coherence)[:, None]
    return (
        np.column_stack([c.ravel() for c in cols]),
        ix.ravel(),
        {"season": base.ravel(), "shift": shape.ravel(), "coherent": gated.ravel()},
    )


def _design(
    history,
    *,
    period,
    cycle=7,
    horizon=None,
    delay=0,
    lead_lags=False,
    partial_fit=False,
):
    """Build the common fixed-origin design and strictly purged label indices."""
    if type(lead_lags) is not bool or type(partial_fit) is not bool:
        raise ValueError("Both clock options must be booleans")
    if horizon is None:
        horizon = period
    if (
        any(type(i) is not int for i in (period, cycle, horizon, delay))
        or min(period, cycle, horizon) < 1
        or horizon > period
        or delay < 0
    ):
        raise ValueError(
            "Use positive integer periods, 1 <= horizon <= period and delay >= 0"
        )
    y = np.asarray(history, dtype=float)
    if y.ndim != 1 or np.isinf(y).any():
        raise ValueError("Expected one series with finite values or missing ticks")
    n = len(y)
    skip = (horizon + delay - 1) // (period * cycle) + 1
    warm = (skip + 2) * period * cycle + delay + max(1, period // 2)
    if n < warm + delay + period:
        raise ValueError("Need more history for seasonal anchors and training")
    origins = np.arange(n, warm - 1, -period)[::-1]
    cutoff = n - delay
    required = 1 if partial_fit else horizon
    origins = np.r_[origins[origins + required <= cutoff], n]
    x, ix, anchors = _rows(
        y, origins, period, cycle, horizon, delay, lead_lags=lead_lags
    )
    if partial_fit:
        # Purge before any label lookup. The forecast rows are always kept.
        keep = ix < cutoff
        keep[-horizon:] = True
        x, ix = x[keep], ix[keep]
        anchors = {name: values[keep] for name, values in anchors.items()}
    return y, x, ix, anchors, horizon


def forecast(
    history,
    *,
    period,
    cycle=7,
    horizon=None,
    delay=0,
    engines=("hist",),
    lead_lags=False,
    partial_fit=False,
):
    """Predict an entire horizon from one prefix. Last delay values are unavailable."""
    y, x, ix, anchors, horizon = _design(
        history,
        period=period,
        cycle=cycle,
        horizon=horizon,
        delay=delay,
        lead_lags=lead_lags,
        partial_fit=partial_fit,
    )
    labels = y[ix[:-horizon]]
    valid = np.isfinite(labels)
    if valid.sum() < 2:
        raise ValueError("Not enough observed targets")
    train = x[:-horizon][valid]
    test = x[-horizon:]
    out = {name: value[-horizon:] for name, value in anchors.items()}
    out["ridge"] = predict("ridge", train, labels[valid], test)
    for engine in engines:
        out[engine] = predict(engine, train, labels[valid], test)
        for key in ("season", "coherent") if engine == "hist" else ("season",):
            delta = labels[valid] - anchors[key][:-horizon][valid]
            out[engine + "_" + key] = out[key] + predict(engine, train, delta, test)
        out[engine + "_blend"] = (out[engine] + out[engine + "_season"]) / 2
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Invalid forecast")
    return out


def update(history, first, *, period, cycle=7, original=None):
    """Separate issue time after tick one. Never pass the realized rest of the period."""
    y, x, ix, _, h = _design(history, period=period, cycle=cycle)
    if h < 2 or np.any(y < 0) or first < 0 or np.isinf(first):
        raise ValueError("Early update requires multiple ticks and nonnegative demand")
    if original is None:
        original = forecast(y, period=h, cycle=cycle)["hist"]
    original = np.asarray(original, dtype=float)
    if original.shape != (h,) or not np.isfinite(original).all():
        raise ValueError("Supply the original forecast for the full period")
    # Keep identical lead rows for the two refits, excluding the observed tick.
    rows = ix.reshape(-1, h)
    train = y[rows[:-1]]
    design = x.reshape(len(rows), h, -1)[:, 1:, :].reshape(-1, x.shape[1])
    observed = np.repeat(np.r_[train[:, 0], first], h - 1)
    target = train[:, 1:].ravel()
    valid = np.isfinite(target)

    if valid.sum() < 2:
        raise ValueError("Not enough remaining training targets for early update")

    def refit(features):
        return predict(
            "hist",
            features[: len(target)][valid],
            target[valid],
            features[len(target) :],
        )

    complete = y[len(y) % h :].reshape(-1, h)
    prior = complete[(complete[:, 0] == 0) & np.isfinite(complete).all(axis=1)]
    active = int(np.sum((prior[:, 1:] > 0).any(axis=1)))
    multiplier = (active + 1) / (len(prior) + 1) if first == 0 else 1.0
    return dict(
        original=original[1:],
        refit=refit(design),
        observed=refit(np.column_stack([design, observed])),
        zero_gate=original[1:] * multiplier,
    ), dict(
        prior_zero=len(prior),
        prior_active=active,
        first_missing=bool(np.isnan(first)),
        multiplier=multiplier,
    )


def _loss(y, p, classification):
    if not np.isfinite(p).all():
        raise ValueError("Invalid predictions")
    if classification:
        if (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1):
            raise ValueError("Invalid probabilities")
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))
    return (p - y) ** 2


def _report(blocks, classification=False):
    metric = "log_loss" if classification else "rmse"

    def score(a):
        return float(a.mean() if classification else np.sqrt(a.mean()))

    methods = list(blocks[0][1])
    folds = []
    for details, losses in blocks:
        if set(losses) != set(methods):
            raise ValueError("Incomplete paired folds")
        folds.append(dict(details, scores={k: score(v) for k, v in losses.items()}))
    pooled = {
        k: score(np.concatenate([losses[k] for _, losses in blocks])) for k in methods
    }
    sensitivity = {}
    counts = np.array([d["rows"] for d, _ in blocks])
    label = "omitted_" + metric
    for key in methods:
        totals = np.array([loss[key].sum() for _, loss in blocks])
        omitted = []
        if len(blocks) > 1:
            omitted = np.maximum(0, totals.sum() - totals) / (counts.sum() - counts)
            if not classification:
                omitted = np.sqrt(omitted)
        sensitivity[key] = {
            "max_error_share": (
                float(totals.max() / totals.sum()) if totals.sum() else 0
            ),
            label: [float(v) for v in omitted],
        }
    comparisons = []
    default = "hist" if "hist" in pooled else "original"
    for name in methods:
        controls = [default]
        if name in ("linear_mean", "past_blend"):
            controls.append("ridge")
        if name.startswith("blend_"):
            controls.extend(
                ("linear_mean", "blend_pooled_lag" + name.rsplit("lag", 1)[1])
            )
        if name == "observed":
            controls.append("refit")
        if name == "catboost_onehot":
            controls.append("catboost")
        for engine in ENGINES:
            if name in (engine + "_recent", engine + "_season", engine + "_blend"):
                controls.append(engine)
        for ref in dict.fromkeys(controls):
            if name == ref:
                continue
            delta = np.array([d["scores"][name] - d["scores"][ref] for d in folds])
            leave = np.array(sensitivity[name][label]) - sensitivity[ref][label]
            comparisons.append(
                dict(
                    method=name,
                    control=ref,
                    change=pooled[name] - pooled[ref],
                    wins=int(sum(delta < 0)),
                    ties=int(sum(delta == 0)),
                    losses=int(sum(delta > 0)),
                    omitted_change=(
                        [float(leave.min()), float(leave.max())] if len(leave) else None
                    ),
                )
            )
    return dict(
        metric=metric,
        folds=folds,
        pooled=pooled,
        sensitivity=sensitivity,
        comparisons=comparisons,
    )


def _blend(history, available_before):
    """Shrink the least squares coefficient towards half by one mean block."""
    eligible = [(num, den) for end, num, den in history if end <= available_before]
    if not eligible:
        return 0.5
    num, den = np.sum(eligible, axis=0)
    if den <= 0:
        return 0.5
    weight = den / len(eligible)
    return float(np.clip((num + weight / 2) / (den + weight), 0, 1))


def series(
    values,
    *,
    period,
    cycle=7,
    horizon=None,
    delay=0,
    folds=4,
    stride=None,
    refresh=False,
    blend_delays=None,
    lead_lags=False,
    partial_fit=False,
    engines=("hist",),
):
    """Expanding windows. Rows within a forecast never update its predictors."""
    horizon = period if horizon is None else horizon
    stride = period if stride is None else stride
    if folds < 2 or stride < horizon or len(values) < horizon + (folds - 1) * stride:
        raise ValueError("Need at least two non-overlapping forecast windows")
    y = np.asarray(values, dtype=float)
    blocks = []
    if "hist" not in engines:
        raise ValueError("Include hist for the linear control")
    if refresh and (delay or horizon != period or horizon < 2):
        raise ValueError("Early update needs a full period and immediate labels")
    if refresh and np.any(y < 0):
        raise ValueError("Early update requires nonnegative demand")
    if blend_delays is not None and (
        not isinstance(blend_delays, (list, tuple))
        or not blend_delays
        or any(type(d) is not int or d < 0 for d in blend_delays)
        or len(set(blend_delays)) != len(blend_delays)
    ):
        raise ValueError("Choose distinct nonnegative delays in blocks for the blend")
    updates = []
    history = []
    for j in reversed(range(folds)):
        origin = len(y) - horizon - stride * j
        start = perf_counter()
        out = forecast(
            y[:origin],
            period=period,
            cycle=cycle,
            horizon=horizon,
            delay=delay,
            engines=engines,
            lead_lags=lead_lags,
            partial_fit=partial_fit,
        )
        weight = _blend(history, origin - delay)
        gap = out["hist"] - out["ridge"]
        out["linear_mean"] = out["ridge"] + 0.5 * gap
        out["past_blend"] = out["ridge"] + weight * gap
        extras = {}
        for lag in blend_delays or ():
            cutoff = origin - delay - lag * stride
            for key, coefficient in blend_weights(history, cutoff).items():
                name = f"blend_{key}_lag{lag}"
                extras[name] = coefficient
                out[name] = out["ridge"] + coefficient * gap
        actual = y[origin : origin + horizon]
        ok = np.isfinite(actual)
        if not ok.any() or np.isinf(actual).any():
            raise ValueError("Invalid evaluation window")
        history.append(
            (
                origin + horizon,
                gap[ok] @ (actual[ok] - out["ridge"][ok]),
                gap[ok] @ gap[ok],
            )
        )
        if refresh:
            after, info = update(
                y[:origin], actual[0], period=period, cycle=cycle, original=out["hist"]
            )
            mask = ok[1:]
            if mask.any():
                updates.append(
                    (
                        dict(info, origin=origin + 1, rows=int(mask.sum())),
                        {
                            k: _loss(actual[1:][mask], v[mask], False)
                            for k, v in after.items()
                        },
                    )
                )
        loss = {k: _loss(actual[ok], v[ok], False) for k, v in out.items()}
        blocks.append(
            (
                dict(
                    origin=origin,
                    hist_weight=weight,
                    **({"blend_weights": extras} if extras else {}),
                    available_before=origin - delay,
                    rows=int(ok.sum()),
                    missing=int((~ok).sum()),
                    seconds=perf_counter() - start,
                    leads=(np.flatnonzero(ok) + 1).tolist(),
                ),
                loss,
            )
        )
    result = _report(blocks)
    if refresh:
        if not updates:
            raise ValueError("No targets available after the first observation")
        result["after_first"] = _report(updates)
        result["after_first"]["skipped_empty"] = folds - len(updates)
    result["by_lead"] = {
        str(i): {
            k: float(
                np.sqrt(
                    np.mean(
                        [
                            loss[k][d["leads"].index(i)]
                            for d, loss in blocks
                            if i in d["leads"]
                        ]
                    )
                )
            )
            for k in result["pooled"]
        }
        for i in sorted({i for d, _ in blocks for i in d["leads"]})
    }
    return result


def _encode(train, test, categorical):
    train = train.copy()
    test = test.copy()
    unknown = {}
    empty = [c for c in train if train[c].isna().all()]
    for col in empty:
        unknown[col] = int(test[col].notna().sum())
    train = train.drop(columns=empty)
    test = test.drop(columns=empty)
    if train.empty:
        raise ValueError("All training predictors are missing")
    for col in train:
        if col in categorical:
            levels = sorted(train[col].dropna().astype(str).unique())
            unseen = test[col].notna() & ~test[col].astype(str).isin(levels)
            unknown[col] = int(unseen.sum())
            if not levels or len(levels) > 255:
                raise ValueError(
                    f"{col}: need 1 to 255 training levels for native histogram splits"
                )
            for part in (train, test):
                codes = pd.Categorical(
                    part[col].astype("string"), categories=levels
                ).codes
                part[col] = np.where(codes < 0, np.nan, codes.astype(float))
        else:
            for part in (train, test):
                numeric = pd.to_numeric(part[col], errors="raise").astype(float)
                if np.isinf(numeric).any():
                    raise ValueError("Infinite predictor")
                part[col] = numeric
    labels = {col: f"f{i}" for i, col in enumerate(train)}
    return (
        train.rename(columns=labels),
        test.rename(columns=labels),
        [labels[c] for c in categorical if c in labels],
        unknown,
    )


def _splits(x, folds, groups, time):
    if folds < 2:
        raise ValueError("Need at least two folds")
    if time is not None:
        if groups is not None:
            raise ValueError("Choose either forward or grouped evaluation")
        t = pd.Series(time).reset_index(drop=True)
        if len(t) != len(x) or t.isna().any():
            raise ValueError("Invalid clock")
        if not (
            pd.api.types.is_numeric_dtype(t) or pd.api.types.is_datetime64_any_dtype(t)
        ):
            raise ValueError("Parse the clock before defining a forward split")
        ticks = np.sort(t.unique())
        start = (len(ticks) + 1) // 2
        if len(ticks) - start < folds:
            raise ValueError("Insufficient distinct times")
        for chunk in np.array_split(ticks[start:], folds):
            yield np.flatnonzero(t < chunk[0]), np.flatnonzero(t.isin(chunk))
    else:
        if groups is None:
            groups = pd.util.hash_pandas_object(x, index=False)
        if len(groups) != len(x) or pd.isna(groups).any():
            raise ValueError("Invalid groups")
        yield from balanced(groups, folds)


def _priors(labels, ticks, window):
    """Both estimates use only training labels, with one pseudocount per class."""
    unique = np.unique(ticks)
    if len(unique) < window:
        raise ValueError("Need a full recent window in the initial fit")
    classes = int(labels.max()) + 1
    recent = labels[ticks >= unique[-window]]

    def estimate(a):
        return (np.bincount(a, minlength=classes) + 1) / (len(a) + classes)

    return estimate(labels), estimate(recent)


def _adjust(probabilities, full, recent):
    weighted = probabilities * (recent / full)
    return weighted / weighted.sum(axis=1, keepdims=True)


def table(
    frame,
    *,
    target,
    features,
    categorical=(),
    orders=None,
    recent_ticks=None,
    classification=False,
    groups=None,
    time=None,
    folds=4,
    engines=("hist",),
):
    """Fit categories inside each fold. Use only declared predictors."""
    if (
        not frame.columns.is_unique
        or not features
        or target in features
        or len(set(features)) != len(features)
    ):
        raise ValueError("Declare unique predictors separately from the target")
    if not set(categorical) <= set(features) or len(set(categorical)) != len(
        categorical
    ):
        raise ValueError("Check categorical columns")
    if "hist" not in engines:
        raise ValueError("Include hist as the matched control")
    for key in (groups, time):
        if isinstance(key, pd.Series) and not key.index.equals(frame.index):
            raise ValueError("Misaligned split key")
    x = frame[list(features)].reset_index(drop=True)
    if orders is not None:
        if (
            not isinstance(orders, dict)
            or not categorical
            or set(orders) != set(categorical)
        ):
            raise ValueError(
                "Provide a complete domain order for each categorical column"
            )
        for c, values in orders.items():
            if (
                not isinstance(values, list)
                or not all(isinstance(z, str) for z in values)
                or len(set(values)) != len(values)
                or not set(x[c].dropna().astype(str)) <= set(values)
            ):
                raise ValueError("Invalid domain order")
    if recent_ticks is not None and (
        time is None
        or not classification
        or type(recent_ticks) is not int
        or recent_ticks < 1
    ):
        raise ValueError(
            "Recent priors need forward classification and a positive tick count"
        )
    label = frame[target]
    if label.isna().any():
        raise ValueError("Missing target")
    if classification:
        y, levels = pd.factorize(label, sort=True)
        if len(levels) < 2:
            raise ValueError("Need multiple classes")
    else:
        y = pd.to_numeric(label, errors="raise").to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite target")
    blocks = []
    for fit, valid in _splits(x, folds, groups, time):
        start = perf_counter()
        if classification and len(np.unique(y[fit])) != len(levels):
            raise ValueError("A class is absent from training")
        a, b, cats, unknown = _encode(x.iloc[fit], x.iloc[valid], categorical)
        out = {}
        if categorical:
            for order in ("ordinal", "reversed", "shuffled"):
                rng = np.random.default_rng(83)
                train, test = a.copy(), b.copy()
                for key in cats:
                    codes = np.arange(a[key].nunique())
                    if order == "reversed":
                        codes = codes[::-1]
                    elif order == "shuffled":
                        codes = rng.permutation(codes)
                    mapping = dict(enumerate(codes))
                    for part in (train, test):
                        part[key] = part[key].map(mapping).astype(float)
                out[order] = predict(
                    "hist", train, y[fit], test, classification=classification
                )
        if orders is not None:
            train, test = a.copy(), b.copy()
            for c, name in zip(
                [c for c in categorical if not x[c].iloc[fit].isna().all()], cats
            ):
                observed = sorted(x[c].iloc[fit].dropna().astype(str).unique())
                mapping = {i: orders[c].index(v) for i, v in enumerate(observed)}
                for part in (train, test):
                    part[name] = part[name].map(mapping).astype(float)
            out["domain_order"] = predict(
                "hist", train, y[fit], test, classification=classification
            )
        for engine in engines:
            out[engine] = predict(
                engine, a, y[fit], b, classification=classification, categorical=cats
            )
        if categorical and "catboost" in engines:
            out["catboost_onehot"] = predict(
                "catboost_onehot",
                a,
                y[fit],
                b,
                classification=classification,
                categorical=cats,
            )
        if len(engines) > 1:
            out["native_mean"] = np.mean([out[e] for e in engines], axis=0)
        rates = {}
        if recent_ticks is not None:
            full, recent = _priors(y[fit], np.asarray(time)[fit], recent_ticks)
            for engine in engines:
                out[engine + "_recent"] = _adjust(out[engine], full, recent)
            shape = out["hist"].shape
            out["prior_full"] = np.broadcast_to(full, shape)
            out["prior_recent"] = np.broadcast_to(recent, shape)
            rates = dict(
                full_prior=full.tolist(),
                recent_prior=recent.tolist(),
                actual_share=(
                    np.bincount(y[valid], minlength=len(full)) / len(valid)
                ).tolist(),
            )
        blocks.append(
            (
                dict(
                    **rates,
                    fit_sha256=row_hash(fit),
                    valid_sha256=row_hash(valid),
                    train=len(fit),
                    rows=len(valid),
                    unseen=unknown,
                    empty_fit=[c for c in features if x[c].iloc[fit].isna().all()],
                    seconds=perf_counter() - start,
                ),
                {k: _loss(y[valid], v, classification) for k, v in out.items()},
            )
        )
    return _report(blocks, classification)


def bind(cmds):
    p = cmds.add_parser("boost-study", help=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("card", type=Path)
    p.add_argument(
        "--match-splits",
        type=Path,
        help="Require a previous tabular report with the same CSV and exact train/validation rows before fitting.",
    )


def check_splits(reference, frame, card, keys, data_sha256):
    """Compare every split up front, including the last one, before any fit."""
    if (
        not isinstance(reference, dict)
        or not data_sha256
        or reference.get("data_sha256") != data_sha256
    ):
        raise ValueError("Reference CSV digest differs")
    prior = reference.get("card")
    if not isinstance(prior, dict) or any(
        prior.get(name) != card.get(name)
        for name in ("target", "task", "groups", "time")
    ):
        raise ValueError("Reference task or split key differs")
    count = card.get("folds", 4)
    rows = reference.get("folds")
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("Reference fold count differs")
    x = frame[list(card["features"])].reset_index(drop=True)
    for i, (fit, valid) in enumerate(
        _splits(x, count, keys.get("groups"), keys.get("time"))
    ):
        item = rows[i]
        if (
            not isinstance(item, dict)
            or item.get("fit_sha256") != row_hash(fit)
            or item.get("valid_sha256") != row_hash(valid)
        ):
            raise ValueError(
                f"Different or missing training or validation row digest in fold {i}"
            )


def run(frame, card, *, reference=None, data_sha256=None):
    options = dict(card)
    kind = options.pop("task")
    target = options.pop("target")
    engines = options.get("engines", ["hist"])
    if (
        not isinstance(engines, list)
        or "hist" not in engines
        or len(set(engines)) != len(engines)
        or not set(engines) <= set(ENGINES)
    ):
        raise ValueError("Use hist and optionally catboost and lightgbm once each")
    if target not in frame or not frame.columns.is_unique:
        raise ValueError("Invalid target or column names")
    with threadpool_limits(limits=1):
        if kind == "series":
            if reference is not None:
                raise ValueError("--match-splits requires a tabular report")
            clock = options.pop("time")
            seconds = options.pop("step_seconds")
            if clock == target or type(seconds) is not int or seconds < 1:
                raise ValueError("Check clock and tick length")
            stamps = pd.to_datetime(frame[clock], errors="raise", utc=True)
            if stamps.isna().any() or not np.all(
                np.diff(stamps.to_numpy(dtype="datetime64[ns]"))
                == np.timedelta64(seconds, "s")
            ):
                raise ValueError(
                    "Supply a regular increasing grid with explicit rows for missing ticks"
                )
            result = series(frame[target].to_numpy(dtype=float), **options)
            for report in (result, result.get("after_first", {})):
                for block in report.get("folds", []):
                    block["start_utc"] = stamps.iloc[block["origin"]].isoformat()
        elif kind in ("regression", "classification"):
            keys = {}
            for name in ("time", "groups"):
                if name in options:
                    key = options.pop(name)
                    if key == target or key in options["features"]:
                        raise ValueError("Exclude split keys from predictors")
                    keys[name] = (
                        pd.to_datetime(frame[key], errors="raise", utc=True)
                        if name == "time"
                        and not pd.api.types.is_numeric_dtype(frame[key])
                        else frame[key]
                    )
            if reference is not None:
                check_splits(reference, frame, card, keys, data_sha256)
            result = table(
                frame,
                target=target,
                classification=kind == "classification",
                **keys,
                **options,
            )
        else:
            raise ValueError("Choose series, regression or classification")
    result.update(
        card=card,
        scope="Development diagnostics only. Freeze decisions before a fresh evaluation.",
        versions={
            pkg: version(pkg)
            for pkg in ["numpy", "pandas", "scikit-learn"]
            + [x for x in engines if x != "hist"]
        },
        code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    return result


def main(args):
    card = json.loads(args.card.read_bytes())
    columns = {name: "string" for name in card.get("categorical", [])}
    if "groups" in card:
        columns[card["groups"]] = "string"
    source = sha256(args.data.read_bytes()).hexdigest()
    reference = None
    if args.match_splits is not None:
        reference = json.loads(args.match_splits.read_bytes())
        if not isinstance(reference, dict):
            raise ValueError("Expected a complete tabular report")
    frame = pd.read_csv(args.data, dtype=columns)
    if sha256(args.data.read_bytes()).hexdigest() != source:
        raise ValueError("Source changed during read")
    result = run(frame, card, reference=reference, data_sha256=source)
    result["data_sha256"] = source
    print(json.dumps(result, allow_nan=False, indent=2))
