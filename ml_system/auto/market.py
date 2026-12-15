"""Frozen decisions and quote-only evaluation. No order placement or credentials."""

from time import monotonic
from hashlib import sha256
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .book import Clock, check, sessions

METHODS = {
    "flat": "No action. Keep this control even if every active rule loses.",
    "queue": "Act in the direction of displayed size imbalance when its magnitude reaches 0.6.",
    "opposite": "Reverse queue direction on exactly the same clocks.",
    "linear": "Fit a ridge model on queue, spread, previous imbalance and one-second return.",
    "flow": "Add normalized order flow, quote age, pressure and available depth or trade features.",
    "tree": "Use a shallow histogram tree on the same features as flow.",
    "average": "Average flow and tree forecasts before applying a common spread and fee filter.",
}


def digest(arr):
    return sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def fit(features, target, seed):
    if len(features) < 100 or len(np.unique(target)) < 2:
        raise ValueError("Provide at least 100 observable training windows with varying targets")
    models = {}
    for name in ("linear", "flow", "tree"):
        model = (
            make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            if name != "tree"
            else HistGradientBoostingRegressor(
                max_iter=64,
                max_leaf_nodes=15,
                min_samples_leaf=40,
                learning_rate=0.06,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=seed,
            )
        )
        x = features.iloc[:, :4] if name == "linear" else features
        models[name] = model.fit(x, target)
    return models


def decide(models, x, fee):
    q = x.queue.to_numpy()
    sides = dict(flat=np.zeros(len(q)), queue=np.sign(q) * (np.abs(q) >= 0.6))
    sides["opposite"] = -sides["queue"]
    windows = [models] if isinstance(models, dict) else models
    forecasts = {
        name: np.mean([w[name].predict(x.iloc[:, :4] if name == "linear" else x) for w in windows], axis=0)
        for name in windows[0]
    }
    forecasts["average"] = 0.5 * (forecasts["tree"] + forecasts["flow"])
    for name, p in forecasts.items():
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite prediction")
        sides[name] = np.sign(p) * (np.abs(p) > x.spread.to_numpy() + 2 * fee)
    return np.stack([sides[k] for k in METHODS]).astype(np.int8)


def compare(clock, sides):
    raw, mask = clock.outcomes()
    if not mask.any():
        raise ValueError("No common measurable opportunity in one session")
    cfg = clock.c
    primary, stress = raw["delay_ms"], raw["stress_ms"]
    rows = {}
    for method, s in zip(METHODS, sides, strict=True):
        active = s[mask] != 0
        long = s[mask] > 0

        def amounts(df):
            gross = np.where(long, df.long.to_numpy()[mask], df.short.to_numpy()[mask])
            legs = np.where(long, df.buy_legs.to_numpy()[mask], df.sell_legs.to_numpy()[mask])
            return gross * active, legs * active

        gross, legs = amounts(primary)
        delayed, cost = amounts(stress)
        fee = cfg["fee_bps"]
        rows[method] = dict(
            actions=int(active.sum()),
            unresolved=int(((s != 0) & ~mask).sum()),
            midpoint_bps=float((primary.move.to_numpy()[mask] * s[mask]).mean()),
            gross_bps=float(gross.mean()),
            net_bps=float((gross - fee * legs).mean()),
            late_net_bps=float((delayed - fee * cost).mean()),
            stress_fee_bps=float((gross - cfg["stress_fee_bps"] * legs).mean()),
            break_even_fee_bps=float(gross.sum() / legs.sum()) if active.any() else None,
        )
    both = primary.clock.to_numpy() & stress.clock.to_numpy()
    return dict(
        scheduled=clock.total,
        history=len(mask),
        matched=int(mask.sum()),
        unknown_clock=int((~both).sum()),
        insufficient_size=int((both & ~mask).sum()),
        scores=rows,
    )


def aggregate(parts):
    out = {}
    for name in METHODS:
        rows = [s["scores"][name] for s in parts]
        out[name] = dict(
            actions=sum(v["actions"] for v in rows),
            unresolved=sum(v["unresolved"] for v in rows),
            positive_sessions=sum(v["net_bps"] > 0 for v in rows),
            **{
                k: float(np.mean([v[k] for v in rows]))
                for k in ("midpoint_bps", "gross_bps", "net_bps", "late_net_bps", "stress_fee_bps")
            },
        )
    return out


def select(parts, cfg):
    scores = aggregate(parts)
    active = sorted(list(METHODS)[1:], key=lambda k: -scores[k]["net_bps"])
    eligible = [
        k
        for k in active
        if scores[k]["actions"] >= cfg["min_check_actions"] and scores[k]["positive_sessions"] == len(parts)
    ]
    return dict(
        selected=eligible[0] if eligible else "flat", challenger=active[0], development=scores, checks=parts
    )


def archive(root, saved, mode):
    path = root / "actions.npz"
    if mode == "write":
        with path.open("xb") as f:
            np.savez_compressed(f, **saved)
    else:
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != set(saved) or any(not np.array_equal(f[k], v) for k, v in saved.items()):
                raise ValueError("Replay diverged from frozen actions")


def freeze(root, path, cfg, notify, until, *, replay=False, effort="card"):
    """Run on training and development labels only. Persist all actions before grading."""
    check(cfg)
    n = cfg["fit_sessions"]
    if effort not in ("card", "quality") or (effort == "quality" and n < 2):
        raise ValueError("Use card or quality with multiple training sessions")
    stop = n + cfg["check_sessions"]
    windows = []
    features, targets, training, checks, hashes = [], [], [], [], []
    models = None
    actions = {}
    with threadpool_limits(limits=1):
        for i, df in enumerate(sessions(path)):
            if monotonic() > until:
                raise TimeoutError("Market time budget exhausted before the next session")
            clock = Clock(df, cfg)
            if i < n:
                # The training target needs observable midpoint prices at the primary delay only.
                origin = clock.outcomes()[0]["delay_ms"]
                obs = origin.clock.to_numpy()
                features.append(clock.features.loc[obs])
                targets.append(origin.move.to_numpy()[obs])
                training.append(
                    dict(rows=len(df), scheduled=clock.total, history=len(obs), labels=int(obs.sum()))
                )
                notify("fit", i + 1)
                continue
            if models is None:
                x = pd.concat(features, ignore_index=True)
                y = np.concatenate(targets)
                models = []
                starts = sorted({0, n // 3, 2 * n // 3}) if effort == "quality" else [0]
                for first in starts:
                    yy = np.concatenate(targets[first:])
                    usable = len(yy) >= 100 and len(np.unique(yy)) >= 2
                    windows.append(dict(first=first, sessions=n-first, rows=len(yy), trained=usable))
                    if first and not usable:
                        continue
                    if monotonic() >= until:
                        raise TimeoutError("Insufficient time to freeze all market windows")
                    models.append(fit(pd.concat(features[first:], ignore_index=True), yy, cfg["seed"]))
            sides = decide(models, clock.features, cfg["fee_bps"])
            if i < stop:
                checks.append(compare(clock, sides))
                notify("check", i + 1)
            else:
                actions[f"side{i}"] = sides
                actions[f"ms{i}"] = clock.grid
                hashes.append(dict(session=i, actions=digest(sides), clocks=digest(clock.grid)))
                notify("predict", i + 1)
    if not hashes:
        raise ValueError("No later session. Supply separate fit, check and audit periods.")
    if monotonic() > until:
        raise TimeoutError("Market search exceeded the budget. The audit remains closed.")
    result = select(checks, cfg)
    result.update(
        training=training,
        windows=windows,
        forecasts=hashes,
        features=list(x.columns),
        fit_rows=len(y),
        feature_rank=int(np.linalg.matrix_rank(x.to_numpy() - x.to_numpy().mean(axis=0))),
        fit_target_std=float(np.std(y)),
        hypotheses=METHODS,
    )
    archive(root, actions, "verify" if replay else "write")
    return result


def grade(root, path, cfg, choice):
    """Grade the frozen choice and the locked challenger. No refit or new selection."""
    first = cfg["fit_sessions"] + cfg["check_sessions"]
    scored = []
    with np.load(root / "actions.npz", allow_pickle=False) as frozen:
        for i, df in enumerate(sessions(path)):
            if i < first:
                continue
            clock = Clock(df, cfg)
            s = frozen[f"side{i}"]
            row = choice["forecasts"][i - first]
            if (
                digest(s) != row["actions"]
                or digest(clock.grid) != row["clocks"]
                or not np.array_equal(frozen[f"ms{i}"], clock.grid)
            ):
                raise ValueError("Frozen clocks or decisions changed")
            scored.append(compare(clock, s))
    if len(scored) != len(choice["forecasts"]):
        raise ValueError("Unexpected audit period")
    return dict(
        scores=aggregate(scored),
        sessions=scored,
        matched=sum(s["matched"] for s in scored),
        history=sum(s["history"] for s in scored),
        scheduled=sum(s["scheduled"] for s in scored),
        inference="Quote simulation only. No fills, impact, borrow, funding or portfolio returns.",
    )
