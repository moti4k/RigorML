"""Fixed five-second top-of-book diagnostic with separate receipt and event clocks.

Inputs are full snapshots in original capture order. Timestamps are UTC microseconds.
The event-only rule is an oracle timing diagnostic. Only outcomes can use future quotes.
"""

import numpy as np
import pandas as pd

REQUIRED = (
    "timestamp",
    "local_timestamp",
    "bids[0].price",
    "asks[0].price",
    "bids[0].amount",
    "asks[0].amount",
)
STEP = 10_000_000
AGE = 300_000
GAP = 750_000


class Replay:
    def __init__(self, frame):
        if len(frame) < 2 or any(k not in frame for k in REQUIRED):
            raise ValueError("Provide timestamped best prices and displayed quantities")
        self.event, self.received, b, a, u, v = [frame[k].to_numpy() for k in REQUIRED]
        for clock in (self.event, self.received):
            if (
                clock.dtype != np.int64
                or np.any(clock < 0)
                or np.any(clock > 10**17)
                or np.any(np.diff(clock) < 0)
            ):
                raise ValueError("Use ordered int64 microsecond clocks in capture order")
        if self.event[-1] - self.event[0] > 2 * 86400 * 1_000_000:
            raise ValueError("Use separate daily files")
        self.ready = np.maximum(self.received, self.event)
        self.bid, self.ask, self.buy, self.sell = [z.astype("float64") for z in (b, a, u, v)]
        ok = (self.bid > 0) & (self.bid < self.ask) & (self.buy > 0) & (self.sell > 0)
        self.valid = ok & np.isfinite(self.bid + self.ask + self.buy + self.sell)
        self.mid = (self.bid + self.ask) / 2
        broken = np.r_[True, np.diff(self.event) > GAP]
        self.segment = np.cumsum(broken | ~self.valid)
        self.live_segment = np.cumsum(broken | ~self.valid | np.r_[True, np.diff(self.ready) > GAP])
        self.imbalance = np.divide(
            self.buy - self.sell, self.buy + self.sell, out=np.zeros(len(b)), where=self.valid
        )

    def at(self, grid, observed):
        clock = self.ready if observed else self.event
        i = clock.searchsorted(grid, side="right") - 1
        j = np.maximum(i, 0)
        # A recently received old quote remains stale. No check on the next arrival.
        valid = (i >= 0) & ((grid - self.event[j]) <= AGE) & self.valid[j]
        return j, valid

    def actions(self, grid, observed=True):
        i, v = self.at(grid, observed)
        j, w = self.at(grid - 1_000_000, observed)
        segment = self.live_segment if observed else self.segment
        ok = v & w & (segment[i] == segment[j])
        x = self.imbalance[i]
        side = np.where(ok & (np.abs(x) >= 0.6), np.sign(x), 0).astype(np.int8)
        return i, ok, side

    def evaluate(self):
        grid = np.arange(
            ((int(self.event[0]) + 1_000_000 + STEP - 1) // STEP) * STEP,
            self.event[-1] + 1,
            STEP,
            dtype=np.int64,
        )
        n, current, side = self.actions(grid)
        e, earlier, oracle = self.actions(grid, False)
        last, past, lag = self.actions(grid - STEP)
        lag = np.where(past & (self.live_segment[n] == self.live_segment[last]), lag, 0)
        known = current & earlier
        # Freeze choices before imposing the common outcome mask.
        policies = {
            "received": side,
            "event_only": oracle,
            "opposite": -side,
            "delayed_signal": lag,
            "flat": np.zeros_like(side),
        }
        mask = known & (self.segment[n] == self.segment[e])
        windows = {}
        for delay in (250000, 750000):
            i, entry = self.at(grid + delay, False)
            j, end = self.at(grid + delay + 5000000, False)
            enough = np.minimum.reduce([self.buy[i], self.sell[i], self.buy[j], self.sell[j]]) >= 0.001
            mask &= (
                entry
                & end
                & enough
                & (self.segment[e] == self.segment[j])
                & (grid + delay + 5000000 <= self.event[-1])
            )
            windows[delay] = (i, j)
        if not mask.any():
            raise ValueError("No matching clocks")
        den = self.mid[e[mask]]

        def payoff(s, delay):
            i, j = (q[mask] for q in windows[delay])
            s = s[mask]
            entry = np.where(s > 0, self.ask[i], self.bid[i])
            exit_price = np.where(s > 0, self.bid[j], self.ask[j])
            legs = (entry + exit_price) / den * (s != 0)
            move = (self.mid[j] - self.mid[i]) * s * 10000 / den
            gross = (exit_price - entry) * s * 10000 / den
            return dict(
                mid_bps=float(move.mean()),
                gross_bps=float(gross.mean()),
                net_bps=float((gross - 0.5 * legs).mean()),
                stress_bps=float((gross - 2 * legs).mean()),
            )

        scores = {}
        for name, signal in policies.items():
            scores[name] = dict(
                actions=int(np.count_nonzero(signal[mask])),
                unresolved=int(np.count_nonzero(signal[~mask])),
                **payoff(signal, 250000),
                late_net_bps=payoff(signal, 750000)["net_bps"],
            )
        latency = self.received - self.event
        return dict(
            rows=len(self.event),
            scheduled=len(grid),
            negative_delays=int((latency < 0).sum()),
            latency_us=np.quantile(latency, [0.5, 0.95, 0.99]).tolist(),
            event_history=int(earlier.sum()),
            receipt_history=int(current.sum()),
            common_history=int(known.sum()),
            not_arrived=int((earlier & (self.received[e] > grid)).sum()),
            action_disagreements=int((known & (oracle != side)).sum()),
            matched=int(mask.sum()),
            scores=scores,
        )


def read(path, symbol, date):
    sessions = []
    begin = pd.Timestamp(date, tz="UTC").value // 1000
    for part in pd.read_csv(path, usecols=["exchange", "symbol", *REQUIRED], chunksize=100000):
        if not (
            part.exchange.eq("binance-futures")
            & part.symbol.eq(symbol)
            & part.local_timestamp.between(begin, begin + 86_400_000_000 - 1)
        ).all():
            raise ValueError("Unexpected symbol, venue or recording date")
        sessions.append(part[list(REQUIRED)])
    return Replay(pd.concat(sessions, ignore_index=True)).evaluate()
