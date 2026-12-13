"""Falsify short-horizon market ideas on recorded quotes. No execution or exchange connection."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["ms", "bid", "ask", "bid_size", "ask_size", "bid_five", "ask_five", "segment"]
RULES = ("queue", "depth", "flow", "agreement", "momentum", "reversal", "flat")


def signals(b, a, qb, qa, db, da, now, past):
    """Use only the sampled state and event history in (past, now]."""
    price = (b+a)/2
    # Signed changes at the best quotes, including price changes (Cont, Kukanov, Stoikov).
    change = ((b[1:] >= b[:-1])*qb[1:] - (b[1:] <= b[:-1])*qb[:-1]
              - (a[1:] <= a[:-1])*qa[1:] + (a[1:] >= a[:-1])*qa[:-1])
    csum = np.r_[0., np.cumsum(change)]
    imbalance = (qb[now]-qa[now]) / (qb[now]+qa[now])
    deep = (db[now]-da[now]) / (db[now]+da[now])
    queue = np.sign(imbalance) * (np.abs(imbalance) >= .6)
    depth = np.sign(deep) * (np.abs(deep) >= .4)
    flow = np.sign(np.round(csum[now]-csum[past], 8))
    move = np.sign(price[now]-price[past])
    return dict(queue=queue, depth=depth, flow=flow, agreement=queue*(queue == depth)*(queue == flow),
                momentum=move, reversal=-move, flat=0*move)


def opportunities(frame, delay=250, horizon=1000, step=5000, age=300, size=.001):
    """Times are integer milliseconds. Unknown outcomes stay missing, including gaps at exit."""
    if (any(type(x) is not int for x in (delay, horizon, step, age)) or min(age, delay) < 0
            or horizon <= 0 or step <= delay+horizon or step < 1000 or not 0 < size < np.inf):
        raise ValueError("Check times, non-overlap and size")
    ms, b, a, qb, qa, db, da, segment = frame[COLUMNS].to_numpy(dtype=float).T
    if (not len(ms) or not np.isfinite([ms, segment]).all() or (ms != np.floor(ms)).any()
            or np.any(np.diff(segment) < 0) or ms.max()-ms.min() > step*2_000_000):
        raise ValueError("Provide one bounded file with ordered segment numbers")
    # Reject reversals of the event clock. Suppress every ambiguous time, including equal stamps.
    clock = np.maximum.accumulate(ms)
    bad_time = np.r_[False, ms[1:] <= clock[:-1]]
    valid = (np.isfinite([b, a, qb, qa, db, da]).all(axis=0) & (b > 0) & (a > b)
             & (qb > 0) & (qa > 0) & (db >= qb) & (da >= qa) & ~bad_time)
    boundaries = np.cumsum(np.r_[True, segment[1:] != segment[:-1]] | ~valid |
                            np.r_[False, np.diff(clock) > 2*age+150])
    grid = np.arange(np.ceil((clock[0]+1000)/step)*step, clock[-1]+1, step)

    def at(t):
        idx = np.searchsorted(clock, t, side="right")-1
        j = idx.clip(0)
        return j, (idx >= 0) & valid[j] & (t-clock[j] <= age) & (t <= clock[-1])

    now, ok = at(grid)
    past, history = at(grid-1000)
    good = ok & history & (boundaries[now] == boundaries[past])
    now, past, grid = now[good], past[good], grid[good]
    # A bad update must not poison later independent segments through the cumulative sum.
    clean = [np.where(valid, x, 1.) for x in (b, a, qb, qa, db, da)]
    rules = signals(*clean, now, past)
    entry, reached = at(grid+delay)
    exit_, observed = at(grid+delay+horizon)
    known = reached & observed & (boundaries[now] == boundaries[exit_])
    mid = (a+b)/2
    for name in RULES:
        s = rules[name]
        long = s > 0
        active = s != 0
        enough = np.where(long, (qa[entry] >= size) & (qb[exit_] >= size),
                          (qb[entry] >= size) & (qa[exit_] >= size))
        measured = active & known & enough
        buy = np.where(long, a[entry], a[exit_])
        sell = np.where(long, b[exit_], b[entry])
        # Normalize long and short to the decision midpoint. Fee unit is bps per side on notional.
        m = mid[now][measured]
        yield name, dict(opportunities=len(s), decisions=int(active.sum()), measured=int(measured.sum()),
                         unknown_clock=int((active & ~known).sum()),
                         insufficient_size=int((active & known & ~enough).sum()),
                         midpoint_bps=float(np.sum(s[measured]*(mid[exit_[measured]]-mid[entry[measured]])/m)*1e4),
                         gross_bps=float(np.sum((sell[measured]-buy[measured])/m)*1e4),
                         fee_multiplier=float(np.sum((buy[measured]+sell[measured])/m)))


def summarize(rows, fees=(0., .5, 2.)):
    """Pool diagnostics by measured round trip, never compound them into a portfolio."""
    if not rows or any(not 0 <= f < np.inf for f in fees):
        raise ValueError("Expected observations and nonnegative fee scenarios")
    totals = {k: sum(row[k] for row in rows) for k in rows[0]}
    n, gross, legs = totals["measured"], totals["gross_bps"], totals["fee_multiplier"]
    return dict(**{k: totals[k] for k in ("opportunities","decisions","measured","unknown_clock","insufficient_size")},
                midpoint_per_trip=totals["midpoint_bps"]/n if n else None,
                gross_per_trip=gross/n if n else None, break_even_side_bps=gross/legs if legs else None,
                net_per_trip={str(f): (gross-f*legs)/n if n else None for f in fees},
                positive_gross_files=sum(r["gross_bps"] > 0 for r in rows), files=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--delay", type=int, default=250)
    parser.add_argument("--horizon", type=int, default=1000)
    parser.add_argument("--size", type=float, default=.001)
    parser.add_argument("--fee", type=float, nargs="+", default=[0., .5, 2.])
    args = parser.parse_args()
    rows = opportunities(pd.read_csv(args.csv), args.delay, args.horizon, size=args.size)
    print(json.dumps({k:summarize([r], args.fee) for k,r in rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
