"""Descriptive event windows. Rescale exchange clocks before comparing the two markets."""

from pathlib import Path
import argparse
import json
import pandas as pd
import numpy as np
from .fetch import EVENTS, fetch
from .study import HERE, stamps, H
from ml_system.auto.seal import sha


def read(path, kind, day):
    scale = 1000 if kind == "spot" and day >= "2025-01" else 1
    frame = pd.read_csv(
        path, header=None, skiprows=int(kind == "tape"), usecols=[0, 1, 4, 6, 7, 8]
    )
    frame.columns = ["start", "open", "close", "end", "quote", "trades"]
    if (
        frame.start.duplicated().any()
        or not frame.start.is_monotonic_increasing
        or not np.isfinite(frame.values).all()
        or (frame.start % (H * scale) != 0).any()
        or (frame.end // scale - frame.start // scale + 1 != H).any()
        or (frame[["open", "close"]] <= 0).any().any()
        or (frame[["quote", "trades"]] < 0).any().any()
    ):
        raise ValueError("Check timestamps, prices and units")
    frame.index = frame.start // scale
    return frame


def study(spot, tape, cut):
    idx = np.arange(cut - 48 * H, cut, H)
    ok = (spot.trades.reindex(idx) > 0) & (tape.trades.reindex(idx) > 0)
    post = spot.trades.reindex(np.arange(cut, cut + 24 * H, H))
    out = dict(
        complete=int(ok.sum()),
        active_spot_after=int((post > 0).sum()),
        missing_after=int(post.isna().sum()),
    )
    if not ok.all():
        return out

    def period(times):
        a, b = spot.loc[times], tape.loc[times]
        x, y = a.quote.sum(), b.quote.sum()
        if min(x, y) <= 0:
            raise ValueError("Unusable turnover")
        basis = (b.close / a.close - 1) * 1e4
        return dict(
            spot_usdt=float(x),
            perp_usdt=float(y),
            share=float(x / (x + y)),
            median_absolute_bp=float(basis.abs().median()),
            signed_close_bp=float(basis.iloc[-1]),
        )

    a, b = period(idx[:24]), period(idx[24:])
    out.update(
        earlier=a,
        last=b,
        change=b["share"] - a["share"],
        joint=b["share"] > a["share"] and b["spot_usdt"] > a["spot_usdt"],
        final_two_hour_move={
            k: float(v.loc[idx[-1], "close"] / v.loc[idx[-2], "open"] - 1)
            for k, v in [("spot", spot), ("perp", tape)]
        },
    )
    return out


def run(root, download=False):
    pins = {
        k: {
            line.split()[1]: line.split()[0]
            for line in (HERE / (k + ".sha256")).read_text().splitlines()
        }
        for k in ("spot", "tape")
    }
    events = {}
    for asset, day in EVENTS.items():
        name = asset + "USDT"
        file = f"{name}-1h-{day[:7]}.zip"
        if download:
            (root / "spot").mkdir(exist_ok=True, parents=True)
            fetch(
                root / "spot",
                f"https://data.binance.vision/data/spot/monthly/klines/{name}/1h/{file}",
            )
        for k in pins:
            if sha(root / k / file) != pins[k][file]:
                raise ValueError("Source mismatch")
        events[asset] = study(
            read(root / "spot" / file, "spot", day),
            read(root / "tape" / file, "tape", day),
            stamps(day)[0],
        )
    joint = sum(x.get("joint", False) for x in events.values())
    return dict(
        events=events, joint=joint, advance=joint >= 3, protocol=sha(HERE / "BASIS.md")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("contracts", type=Path)
    p.add_argument("--fetch-spot", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            run(args.contracts, args.fetch_spot),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )
