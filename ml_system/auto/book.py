"""Causal feature clocks and a separate, delayed quote evaluator for a single instrument."""

from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED = ("session", "ms", "segment", "bid", "ask", "bid_size", "ask_size")
OPTIONAL = ("bid_five", "ask_five", "signed_volume")
TIMES = ("horizon_ms", "step_ms", "delay_ms", "stress_ms", "max_age_ms")
COUNTS = ("fit_sessions", "check_sessions", "min_check_actions", "seed")


def check(c):
    numbers = ("fee_bps", "stress_fee_bps", "size")
    if (
        set(c) != {*TIMES, *COUNTS, *numbers, "metric", "split"}
        or c["split"] != "time"
        or c["metric"] != "net_bps"
    ):
        raise ValueError("Use the explicit time and net_bps market contract")
    if any(type(c[k]) is not int or c[k] < 0 for k in TIMES + COUNTS) or any(
        type(c[k]) not in (int, float) or not np.isfinite(c[k]) for k in numbers
    ):
        raise ValueError("Expected finite market settings and nonnegative integer clocks")
    if not (
        c["fit_sessions"] >= 1
        and c["check_sessions"] >= 2
        and c["min_check_actions"] >= 1
        and c["step_ms"] >= 1000
        and 0 < c["horizon_ms"]
        and c["delay_ms"] <= c["stress_ms"] < c["step_ms"] - c["horizon_ms"]
        and 0 <= c["fee_bps"] <= c["stress_fee_bps"]
        and c["size"] > 0
    ):
        raise ValueError("Check session counts, non-overlap, delays, fees and size")


def sessions(path):
    """Use one row group at a time for partitioned files. Never infer sessions from calendar dates."""
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        file = pq.ParquetFile(path)
        fields = file.schema_arrow.names
        parts = (file.read_row_group(i).to_pandas() for i in range(file.num_row_groups))
    else:
        fields = list(pd.read_csv(path, nrows=0))
        parts = pd.read_csv(path, chunksize=120000, dtype={"session": str})
    if not set(REQUIRED) <= set(fields) or set(fields) - set(REQUIRED + OPTIONAL):
        raise ValueError(
            "Use one instrument and only the documented session, quote and optional flow fields"
        )
    if ("bid_five" in fields) != ("ask_five" in fields):
        raise ValueError("Supply both cumulative sizes or neither")
    seen = set()
    last = None
    stop = None
    pending = []
    for part in parts:
        if part.session.isna().any():
            raise ValueError("Missing session")
        for _, piece in part.groupby(part.session.ne(part.session.shift()).cumsum(), sort=False):
            ident = piece.session.iloc[0]
            t = piece.ms.to_numpy(dtype=float)
            if (
                not np.isfinite(t).all()
                or (np.abs(t) > 2**52).any()
                or (np.floor(t) != t).any()
                or (np.diff(t) <= 0).any()
                or (stop is not None and t[0] <= stop)
            ):
                raise ValueError("Provide unique, strictly ordered integer milliseconds across sessions")
            if ident != last:
                if ident in seen:
                    raise ValueError("Session repeated out of order")
                if pending:
                    yield pd.concat(pending, ignore_index=True)
                    pending = []
                seen.add(ident)
                last = ident
            stop = t[-1]
            pending.append(piece)
    if pending:
        yield pd.concat(pending, ignore_index=True)


class Clock:
    def __init__(self, df, cfg):
        self.c = cfg
        t = self.time = df.ms.to_numpy(dtype=np.int64)
        seg, b, a, qb, qa = df[["segment", "bid", "ask", "bid_size", "ask_size"]].to_numpy(dtype=float).T
        if not np.isfinite(seg).all() or (np.diff(seg) < 0).any():
            raise ValueError("Segment identifiers must be finite and ordered")
        self.b, self.a, self.qb, self.qa = b, a, qb, qa
        age = cfg["max_age_ms"]
        ok = np.isfinite([b, a, qb, qa]).all(axis=0) & (b > 0) & (a > b) & (qb > 0) & (qa > 0)
        if "bid_five" in df:
            db, da = df[["bid_five", "ask_five"]].to_numpy(dtype=float).T
            ok &= (db >= qb) & (da >= qa) & np.isfinite(db) & np.isfinite(da)
        if "signed_volume" in df:
            trades = df.signed_volume.to_numpy(dtype=float)
            ok &= np.isfinite(trades)
        self.valid = ok
        broken = np.r_[True, (seg[1:] != seg[:-1]) | (np.diff(t) > 2 * age + 150)]
        self.boundary = np.cumsum(broken | ~ok)
        step = cfg["step_ms"]
        if t[-1] - t[0] > 2_000_000 * step:
            raise ValueError("Split long recordings into bounded sessions")
        first = ((int(t[0]) + 1000 + step - 1) // step) * step
        g = np.arange(first, t[-1] + 1, step, dtype=np.int64)
        self.total = len(g)
        n, current = self.at(g)
        p, past = self.at(g - 1000)
        keep = current & past & (self.boundary[n] == self.boundary[p])
        n, p = n[keep], p[keep]
        self.grid = g[keep]
        self.n = n
        if not len(n):
            raise ValueError("No complete history in this session")
        mid = self.mid = (b + a) / 2
        # A reset or invalid tick cannot leak into a later window.
        diff = (
            (b[1:] >= b[:-1]) * qb[1:]
            - (b[1:] <= b[:-1]) * qb[:-1]
            - (a[1:] <= a[:-1]) * qa[1:]
            + (a[1:] >= a[:-1]) * qa[:-1]
        )
        cum = np.r_[0.0, np.cumsum(np.where(ok[1:] & ok[:-1] & ~broken[1:], diff, 0.0))]
        imbalance = (qb[n] - qa[n]) / (qb[n] + qa[n])
        spread = (a[n] - b[n]) / mid[n] * 10000
        x = dict(
            queue=imbalance,
            spread=spread,
            previous=(qb[p] - qa[p]) / (qb[p] + qa[p]),
            momentum=10000 * (mid[n] / mid[p] - 1),
            flow=np.arcsinh((cum[n] - cum[p]) / (qb[n] + qa[n])),
            pressure=spread * imbalance,
            age=self.grid - t[n],
        )
        if "bid_five" in df:
            x["depth"] = (db[n] - da[n]) / (db[n] + da[n])
            x["shape"] = imbalance - x["depth"]
        if "signed_volume" in df:
            history = np.cumsum(np.where(ok, trades, 0.0))
            x["traded"] = np.arcsinh((history[n] - history[p]) / (qb[n] + qa[n]))
        self.features = pd.DataFrame(x)
        if not np.isfinite(self.features.to_numpy()).all():
            raise ValueError("Invalid feature scale")

    def at(self, t):
        ix = np.searchsorted(self.time, t, side="right") - 1
        j = np.maximum(ix, 0)
        return (
            j,
            (ix >= 0) & (t <= self.time[-1]) & (t - self.time[j] <= self.c["max_age_ms"]) & self.valid[j],
        )

    def outcomes(self):
        """Labels live here only. Apply a common availability mask *after* forming all actions."""
        out = {}
        common = np.ones(len(self.grid), dtype=bool)
        for key in ("delay_ms", "stress_ms"):
            begin = self.grid + self.c[key]
            i, entry = self.at(begin)
            j, end = self.at(begin + self.c["horizon_ms"])
            clock = entry & end & (self.boundary[j] == self.boundary[self.n])
            enough = np.minimum.reduce([self.qb[i], self.qa[i], self.qb[j], self.qa[j]]) >= self.c["size"]
            ok = clock & enough
            common &= ok
            denom = self.mid[self.n]
            out[key] = pd.DataFrame(
                dict(
                    move=(self.mid[j] - self.mid[i]) / denom * 10000,
                    long=(self.b[j] - self.a[i]) / denom * 10000,
                    short=(self.b[i] - self.a[j]) / denom * 10000,
                    buy_legs=(self.a[i] + self.b[j]) / denom,
                    sell_legs=(self.b[i] + self.a[j]) / denom,
                    clock=clock,
                    enough=enough,
                    known=ok,
                )
            )
        return out, common
