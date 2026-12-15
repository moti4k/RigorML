"""Fit fixed source ablations, seal predictions, score all sites together on common clocks."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml_system.auto import augment
from ml_system.auto.seal import load, save, sha
from ..risk import design

HERE = Path(__file__).parent
AIR = "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4"
WINDOWS = {"air": ("2015-03-01", "2016-03-01", 168), "risk": ("2023-01-01", "2025-01-01", 4)}


def stamp():
    return dict(
        adapter=sha(__file__),
        runner=sha(augment.__file__),
        plan=sha(HERE / "PROTOCOL.md"),
        risk=sha(design.__file__),
        files=dict(air=AIR, **design.DIGESTS),
    )


def air(raw):
    path = raw / "air.zip"
    if sha(path) != AIR:
        raise ValueError("Air snapshot changed")
    grid = pd.date_range("2013-03-01", "2017-03-01", freq="h", inclusive="left")
    frames = {}
    with (
        ZipFile(path) as outer,
        ZipFile(BytesIO(outer.read("PRSA2017_Data_20130301-20170228.zip"))) as z,
    ):
        for name in sorted(z.namelist()):
            if not name.endswith(".csv"):
                continue
            f = pd.read_csv(BytesIO(z.read(name)))
            station = f.station.iloc[0]
            if (
                not f.station.eq(station).all()
                or station in frames
                or not pd.to_datetime(f[["year", "month", "day", "hour"]]).equals(pd.Series(grid))
            ):
                raise ValueError("Nonunique or incomplete timestamp grid")
            frames[station] = f
    if len(frames) != 12:
        raise ValueError("Incomplete panel")
    pm = pd.DataFrame({k: f["PM2.5"] for k, f in frames.items()})
    phase = np.arange(len(pm))[:, None] * 2 * np.pi / np.array([24, 365.25 * 24])
    for key, f in frames.items():
        local = pm[key].shift(1)
        target = pm[key].shift(-6)
        others = pm.drop(columns=key)
        med = others.median(axis=1).where(others.count(axis=1) >= 6)
        spread = others.sub(med, axis=0).abs().median(axis=1).shift(1)
        contrast = med.shift(1) - local
        # A bounded weight, from disagreement relative to the cross-site gap.
        confidence = contrast.abs() / (1 + contrast.abs() + spread)
        signal = confidence * contrast
        x = np.column_stack(
            [
                local,
                local.diff(),
                local.diff(6),
                local.diff(24),
                local.rolling(24, min_periods=18).mean(),
                np.cos(phase),
                np.sin(phase),
            ]
        )
        weather = f[["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]].shift(1)
        mask = contrast.notna().astype(float)
        inputs = dict(
            mask=mask,
            peer=[mask, contrast],
            delayed=[med.shift(6).notna(), med.shift(6) - local],
            old=[med.shift(169).notna(), med.shift(169) - local],
            second=weather,
            both=[mask, contrast, weather],
            interaction=[mask, signal],
            combined=[mask, contrast, signal],
            second_delayed=f[["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]].shift(6),
        )
        yield key, grid, x, pack(inputs), local.to_numpy(), target.to_numpy(), 7


def pack(groups):
    return {
        k: np.column_stack(v if isinstance(v, list) else [v]).astype(float)
        for k, v in groups.items()
    }


def risk(raw):
    px = design.data(raw)
    grid = pd.to_datetime(px.index)
    ret = np.log(px).diff() * 100
    features = [
        pd.concat(
            [0.5 * np.log(r.pow(2).rolling(n).mean().clip(lower=1e-12)) for n in (1, 7, 28, 56)],
            axis=1,
            ignore_index=True,
        )
        for _, r in ret.items()
    ]
    for i, asset in enumerate(("btc", "eth")):
        x = features[i]
        peer = features[1 - i]
        chain = pd.read_csv(
            raw / (asset + ".csv"),
            index_col="time",
            usecols=["time", "TxCnt", "AdrActCnt", "FeeTotNtv"],
        ).loc[px.index]
        v = np.log1p(chain)
        activity = v.rolling(7).mean() - v.rolling(28).mean()
        delta = peer[1] - x[1]
        confidence = delta.abs() / (1 + delta.abs() + (peer[1] - peer[3]).abs())
        signal = delta * confidence
        groups = dict(
            mask=peer.notna().all(axis=1),
            peer=peer,
            delayed=peer.shift(7),
            old=peer.shift(28),
            second=activity.shift(2),
            second_delayed=activity.shift(7),
            second_old=activity.shift(30),
            both=[peer, activity.shift(2)],
            interaction=signal,
            combined=[peer, signal],
        )
        ix = np.arange(84, len(x), 7)
        y = x[1].shift(-7).to_numpy()[ix]
        yield (
            asset,
            grid[ix],
            x.to_numpy()[ix],
            {k: a[ix] for k, a in pack(groups).items()},
            np.zeros(len(ix)),
            y,
            7,
        )


def cases(raw):
    for domain, fn in [("air", air), ("risk", risk)]:
        start, cut, _ = WINDOWS[domain]
        for name, clock, x, extra, offset, y, wait in fn(raw):
            delta = np.timedelta64(wait, "h" if domain == "air" else "D")
            for phase, boundary in [("check", start), ("audit", cut)]:
                train = np.flatnonzero(
                    (clock + delta < pd.Timestamp(boundary)) & np.isfinite(y) & np.isfinite(x[:, 0])
                )
                q = np.flatnonzero(
                    (clock >= boundary) & ((clock < cut) if phase == "check" else True)
                )
                # All query times stay on the grid, even when a target is missing.
                if phase == "check":
                    q = q[clock[q] + delta < pd.Timestamp(cut)]
                yield domain, name, phase, train, q, x, extra, offset, y


def freeze(raw, root):
    source = stamp()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    files = {}
    for domain, name, phase, train, q, x, extra, offset, y in cases(raw):
        bank = augment.predict(x, extra, train, y[train] - offset[train], q)
        path = root / f"{domain}-{name}-{phase}.npz"
        with path.open("xb") as h:
            np.savez(h, **{k: v + offset[q] for k, v in bank.items()})
        files[path.name] = dict(sha256=sha(path), train=len(train), queries=len(q))
    if stamp() != source:
        raise ValueError("Changed implementation")
    return save(root / "frozen.json", dict(files=files, source=source))


def assess(raw, root, expected):
    lock = load(root / "frozen.json", expected)
    if lock["source"] != stamp():
        raise ValueError("Wrong implementation")
    sets = {}
    for domain, name, phase, train, q, x, extra, offset, y in cases(raw):
        path = root / f"{domain}-{name}-{phase}.npz"
        if lock["files"].get(path.name) != dict(sha256=sha(path), train=len(train), queries=len(q)):
            raise ValueError("Changed fit or prediction")
        valid = np.isfinite(y[q]) & np.isfinite(x[q, 0])
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != {"local", *extra}:
                raise ValueError("Incomplete panel")
            row = {}
            for k in f:
                p = f[k]
                if p.shape != (len(q),) or not np.isfinite(p[valid]).all():
                    raise ValueError("Missing or nonfinite forecasts on scored rows")
                row[k] = np.where(valid, (p - y[q]) ** 2, np.nan)
        sets.setdefault((domain, phase), {})[name] = row
    result = {}
    for (domain, phase), records in sets.items():
        losses = {
            k: np.column_stack([v[k] for v in records.values()])
            for k in next(iter(records.values()))
        }
        scores = {k: float(np.sqrt(np.nanmean(mat))) for k, mat in losses.items()}
        sites = {
            k: {m: float(np.sqrt(np.nanmean(v))) for m, v in rec.items()}
            for k, rec in records.items()
        }
        paired = augment.paired(
            losses["mask"], losses["peer"], block=WINDOWS[domain][2], comparisons=2
        )
        result[domain + "_" + phase] = dict(
            scores=scores, by_entity=sites, primary=paired, clocks=len(losses["local"])
        )
    if stamp() != lock["source"]:
        raise ValueError("Changed evaluator")
    return save(root / "results.json", dict(panel=expected, **lock, results=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("freeze", "assess"))
    p.add_argument("raw", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--expect")
    args = p.parse_args()
    if args.step == "freeze":
        print(freeze(args.raw, args.root))
    else:
        print(assess(args.raw, args.root, args.expect))
