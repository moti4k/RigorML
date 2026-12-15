"""One local, chronological regression experiment on a permitted auxiliary snapshot stream."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import augment, sources, temporal
from .seal import encode, load, save, sha, source


def stamp(data, feed, card):
    return dict(
        data=sha(data),
        feed=sha(feed),
        card=sha(card),
        runner=sha(__file__),
        metrics=sha(augment.__file__),
        inventory=sha(sources.__file__),
        diagnostic=sha(temporal.__file__),
        engine=source(),
    )


def clocks(frame, names):
    for k in names:
        if k not in frame or frame[k].dtype.kind != "i" or (frame[k] < 0).any():
            raise ValueError(f"{k} must contain nonnegative integer ticks")
    return (frame[k].to_numpy() for k in names)


def prepare(data, feed, spec):
    cfg = spec["pilot"]
    role = cfg["role"]
    stock = sources.inventory(spec, sources.names(feed))
    if (
        role not in stock
        or role in sources.AUDIT_ONLY
        or stock[role]["match"] != "mapped"
        or stock[role]["rights"] != "permitted"
        or stock[role]["clock"] not in ("on_time", "scenario")
    ):
        raise ValueError(
            "Require explicit source fields, permitted offline training, clock review and basis"
        )
    fields = spec["source_inventory"][role]["columns"]
    target = spec["contract"]["target"]
    features = cfg["features"]
    if spec["contract"]["metric"] != "rmse" or spec["contract"]["split"] != "time":
        raise ValueError("The matched pilot supports time-split RMSE")
    reserved = {target, "decision", "label_ready", "event", "receipt"}
    if (
        not isinstance(features, list)
        or not features
        or not all(isinstance(s, str) and s for s in features)
        or len(set(features)) != len(features)
        or set(features + fields) & reserved
        or set(fields) & set(features)
        or target in ("decision", "label_ready", "event", "receipt")
    ):
        raise ValueError("Separate candidate, control, label and clock columns")
    for path in (data, feed):
        header = sources.names(path)
        if path.suffix.lower() != ".csv" or len(set(header)) != len(header):
            raise ValueError("Use CSV with unique field names")
    if any(type(cfg[k]) is not int or cfg[k] <= 0 for k in ("split_at", "stress", "block")):
        raise ValueError("Use positive integers for split_at, stress and block")
    base = pd.read_csv(data, usecols=["decision", "label_ready", *features])
    side = pd.read_csv(feed, usecols=["event", "receipt", *fields])
    t, known = clocks(base, ("decision", "label_ready"))
    e, r = clocks(side, ("event", "receipt"))
    if len(t) < 80 or not np.all(np.diff(t) == np.diff(t)[0]) or t[0] >= t[1] or np.any(known < t):
        raise ValueError(
            "Use one ordered regular grid, retaining gaps, with valid label availability"
        )
    train = np.flatnonzero((t < cfg["split_at"]) & (known < cfg["split_at"]))
    check = np.flatnonzero(t >= cfg["split_at"])
    if len(train) < 48 or len(check) < max(32, 4 * cfg["block"]):
        raise ValueError("Insufficient fit or development history")
    # Read outcomes only at eligible training indices. No validation labels in the solver.
    y = pd.read_csv(data, usecols=[target], nrows=int(train[-1]) + 1).iloc[train, 0].to_numpy(float)
    if np.isinf(y).any() or np.isfinite(y).sum() < 48:
        raise ValueError("Insufficient finite fit labels")
    missing = int(np.isnan(y).sum())
    train, y = train[np.isfinite(y)], y[np.isfinite(y)]
    base = base[features].to_numpy(float)
    values = side[fields].to_numpy(float)
    if not len(values) or np.isinf(values).any():
        raise ValueError("Expected finite values or missing cells")

    def get(lag):
        ids = augment.align(t, e, r, max_age=cfg["max_age"], lag=lag)
        seen = ids >= 0
        arr = np.full((len(t), len(fields)), np.nan)
        arr[seen] = values[ids[seen]]
        return arr

    raw, stale = get(0), get(cfg["stress"])
    mask = np.isfinite(raw).astype(float)
    if (mask[train].sum(0) < 12).any():
        raise ValueError("Too few observations. Check clocks and capture coverage.")
    bank = dict(
        mask=mask,
        source=np.column_stack([mask, raw]),
        stressed_mask=np.isfinite(stale).astype(float),
        stressed=np.column_stack([np.isfinite(stale), stale]),
    )
    # Control theory analogy. Test deviations from a slow state separately and jointly.
    past = pd.DataFrame(raw).shift(1).ewm(span=12, adjust=False, min_periods=3).mean().to_numpy()
    change = raw - past
    bank.update(
        innovation=np.column_stack([mask, change]), combined=np.column_stack([mask, raw, change])
    )
    forecasts = augment.predict(base, bank, train, y, check)
    info = dict(
        role=role,
        clock=stock[role]["clock"],
        rows=dict(
            train=len(train),
            missing_labels=missing,
            purged=len(t) - len(train) - len(check) - missing,
            check=len(check),
        ),
        coverage=dict(
            fit=float(mask[train].mean()),
            check=float(mask[check].mean()),
            delayed=float(np.isfinite(stale[check]).mean()),
        ),
        diagnostic=temporal.analyze(raw[train, 0], y, train),
    )
    return forecasts, check, info


def freeze(root, data, feed, card):
    origin = stamp(data, feed, card)
    spec = json.loads(card.read_bytes())
    bank, ix, info = prepare(data, feed, spec)
    if origin != stamp(data, feed, card):
        raise ValueError("Inputs changed during fitting")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = root / "forecasts.npz"
    with path.open("xb") as f:
        np.savez(f, index=ix, **bank)
    return save(root / "pilot.json", dict(source=origin, forecasts=sha(path), **info))


def assess(root, data, feed, card, ticket):
    rec = load(root / "pilot.json", ticket)
    path = root / "forecasts.npz"

    def check():
        if rec["source"] != stamp(data, feed, card) or rec["forecasts"] != sha(path):
            raise ValueError("Changed inputs or forecasts")

    check()
    spec = json.loads(card.read_bytes())
    with np.load(path, allow_pickle=False) as f:
        y = (
            pd.read_csv(data, usecols=[spec["contract"]["target"]])
            .iloc[f["index"], 0]
            .to_numpy(float)
        )
        if np.isinf(y).any() or np.isfinite(y).sum() < 32:
            raise ValueError("Supply at least 32 finite development outcomes")
        loss = {k: np.square(y - f[k])[:, None] for k in f.files if k != "index"}
    primary = augment.paired(loss["mask"], loss["source"], block=spec["pilot"]["block"])
    scores = {k: float(np.sqrt(np.nanmean(v))) for k, v in loss.items()}
    retention = augment.paired(
        loss["stressed_mask"], loss["stressed"], block=spec["pilot"]["block"]
    )
    robust = (
        primary["interval"][0] > 0
        and retention["interval"][0] > 0
        and max(scores["source"], scores["stressed"]) < scores["local"]
        and rec["coverage"]["delayed"] > 0
    )
    result = dict(
        receipt=ticket,
        scope="development",
        primary=primary,
        sensitivity=retention,
        rows=rec["rows"],
        clock=rec["clock"],
        rmse=scores,
        coverage=rec["coverage"],
        diagnostic=rec["diagnostic"],
        next_test="Replicate on new time and entities before costing acquisition"
        if robust
        else "Keep the control. Review missingness, delay and disagreement before requesting more data.",
        note="One predeclared contrast, conditional on fitted models and supplied clocks. No execution or purchase.",
    )
    check()
    output = root / "results.json"
    if output.exists():
        if output.read_bytes() != encode(result):
            raise ValueError("Report changed")
    else:
        save(output, result)
    return result


def bind(cmds):
    p = cmds.add_parser("pilot", help="Measure the incremental value of a timestamped source")
    p.add_argument("step", choices=("freeze", "assess"))
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("feed", type=Path)
    p.add_argument("card", type=Path)
    p.add_argument("--expect")


def main(a):
    args = a.root, a.data, a.feed, a.card
    if a.step == "freeze":
        print(freeze(*args))
    else:
        print(json.dumps(assess(*args, a.expect), indent=2, allow_nan=False))
