"""Offline evaluation across scheduled exits. Supply the verified archives."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml_system.auto import carry, rank_risk as risk, seal
from .fetch import EVENTS, PEERS

H = carry.HOUR
HERE = Path(__file__).parent


def stamps(day):
    cutoff = int(pd.Timestamp(day, tz="UTC").timestamp() * 1000) + 9 * H
    return cutoff, [cutoff - 50 * H, cutoff - 26 * H, cutoff - 20 * H]


def verified(root):
    for sub, pin in [(root, "marks"), (root / "tape", "tape")]:
        for row in (HERE / (pin + ".sha256")).read_text().splitlines():
            expected, file = row.split()
            if seal.sha(sub / file) != expected:
                raise ValueError(f"Bad digest {file}")


def load(root, name, day):
    s = f"{name}USDT"
    m = pd.read_csv(root / f"{s}-1h-{day[:7]}.zip")
    f = pd.read_csv(root / f"{s}-fundingRate-{day[:7]}.zip")
    if not m.open_time.is_unique or not m.open_time.is_monotonic_increasing:
        raise ValueError("Unordered or duplicate marks")
    return dict(zip(m.open_time, m.open, strict=True)), list(
        f.itertuples(index=False, name=None)
    )


def availability(root, exit_name, day, marks, funding):
    cut, _ = stamps(day)
    frame = pd.read_csv(root / "tape" / f"{exit_name}USDT-1h-{day[:7]}.zip")
    active = frame.loc[frame["count"] > 0]
    if not frame.open_time.is_unique or not frame.open_time.is_monotonic_increasing:
        raise ValueError("Duplicate or out-of-order trade candles")
    after = int(active.loc[active.open_time >= cut, "count"].sum())
    before = int(active.loc[active.open_time == cut - H, "count"].sum())

    def rows(kind, fields):
        df = pd.read_csv(
            root / "tape" / f"{exit_name}USDT-{kind}-{day}.zip", usecols=fields
        )
        return df[fields].itertuples(index=False, name=None)

    detail = carry.reconcile(
        rows("trades", ["time", "id", "price", "qty"]),
        rows(
            "aggTrades",
            ["transact_time", "first_trade_id", "last_trade_id", "price", "quantity"],
        ),
        cut,
        after,
    )
    return dict(
        last_hour_trades=before,
        trades_after=after,
        consistent=bool(before and not after and not detail["matched"]),
        post_cutoff_mark_rows=sum(t >= cut for t in marks),
        post_cutoff_funding_rows=sum(t >= cut for t, _, _ in funding),
        tape=detail,
    )


def forecast(marks, start, i):
    p = np.asarray(
        [[data[t] for data in marks] for t in range(start - 60 * H, start + 1, H)]
    )
    if p.min() <= 0 or not np.isfinite(p).all():
        raise ValueError("Incomplete prefix")
    x = np.diff(np.log(p), axis=0)
    prob = risk.forecast(x, seed=5200 + i)
    prob["relative_independent"] = risk.forecast(
        x - x.mean(1, keepdims=True), seed=5200 + i
    )["independent"]
    return {k: v.tolist() for k, v in prob.items()}


def windows(root):
    for exit_name, day in EVENTS.items():
        cut, starts = stamps(day)
        panel = {k: load(root, k, day) for k in sorted([exit_name] + PEERS)}
        yield exit_name, day, cut, starts, panel


def freeze(root):
    return dict(
        code={
            p.name: seal.sha(p)
            for p in (
                Path(risk.__file__),
                Path(carry.__file__),
                Path(__file__),
                HERE / "PROTOCOL.md",
                HERE / "TAPE.md",
                HERE / "marks.sha256",
                HERE / "tape.sha256",
            )
        },
        events={
            name: [
                forecast([m for m, _ in data.values()], t, i)
                for i, t in enumerate(starts)
            ]
            for name, _, _, starts, data in windows(root)
        },
    )


def scores(forecasts, values):
    y = risk.observed(values)
    return {k: risk.rps(v, y) for k, v in forecasts.items()}


def grade(panel, name, cut, start, forecasts):
    end = start + 24 * H
    rows = {
        k: carry.long_mark(m, f, start, min(end, cut - 2 * H) if k == name else end)
        for k, (m, f) in panel.items()
    }
    raw = [r["gross"] for r in rows.values()]
    net = [r["net"] for r in rows.values()]
    impact = np.abs(np.subtract(net, raw))
    gross, funded = scores(forecasts, raw), scores(forecasts, net)
    stress = {}
    if end > cut:
        for pct in (1, 5):
            m, f = panel[name]
            returns = net.copy()
            returns[list(panel).index(name)] = carry.long_mark(
                m, f, start, cut - 2 * H, haircut=pct / 100
            )["net"]
            stress[str(pct)] = scores(forecasts, returns)
    return dict(
        gross=gross,
        funded=funded,
        stress=stress,
        changed_items=int(
            np.any(risk.observed(raw) != risk.observed(net), axis=1).sum()
        ),
        winner_changed=min(gross, key=gross.get) != min(funded, key=funded.get),
        funding_events=sum(r["count"] for r in rows.values()),
        max_offset_ms=max(r["max_offset_ms"] for r in rows.values()),
        max_abs_bps=float(impact.max() * 10000),
        boundary_events=sum(r["boundary_events"] for r in rows.values()),
    )


def summarize(events):
    def avg(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    primary = {
        k: avg([w["funded"] for w in e["windows"][:2]]) for k, e in events.items()
    }
    means = avg(list(primary.values()))
    wins = sum(
        r["relative_independent"] < min(r["uniform"], r["independent"])
        for r in primary.values()
    )
    clean = [r for k, r in primary.items() if events[k]["archive"]["consistent"]]
    return dict(
        primary=primary,
        mean=means,
        consistent_only=avg(clean) if clean else None,
        wins=wins,
        candidate=wins >= 3
        and means["relative_independent"] < min(means["uniform"], means["independent"]),
        stress={
            pct: avg(
                [
                    e["windows"][2]["stress"][pct]
                    if pct != "0"
                    else e["windows"][2]["funded"]
                    for e in events.values()
                ]
            )
            for pct in ("0", "1", "5")
        },
    )


def audit(root, lock):
    events = {}
    for name, day, cut, starts, panel in windows(root):
        events[name] = dict(
            archive=availability(root, name, day, *panel[name]),
            windows=[
                grade(panel, name, cut, t, f)
                for t, f in zip(starts, lock["events"][name], strict=True)
            ],
        )
    return dict(events=events, **summarize(events))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--audit", metavar="SHA256")
    a = parser.parse_args()
    verified(a.root)
    with threadpool_limits(limits=1):
        fresh = freeze(a.root)
        if not a.audit:
            print(seal.save(a.lock, fresh))
            return
        lock = seal.load(a.lock, a.audit)
        if lock != fresh:
            raise ValueError("Forecast replay differs")
        print(
            seal.encode(dict(receipt=a.audit, **audit(a.root, lock))).decode(), end=""
        )


if __name__ == "__main__":
    main()
