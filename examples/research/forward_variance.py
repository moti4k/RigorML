"""Offline five-minute variance forecast from 720 completed one-minute bars.

No network, account or order access. Timestamps are Unix milliseconds. The
first minute after the information cutoff is reserved for issuing the forecast.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from ml_system.auto.precision_mix import blend, precision_weight

MINUTE = 60000
N = 720
WINDOWS = (5, 30, 120)
FLOOR = 1e-6


def parse(rows, cutoff):
    """Validate UTC spot kline rows with open and inclusive close timestamps."""
    if type(cutoff) is not int or cutoff % MINUTE or len(rows) != N:
        raise ValueError("Expected 720 minutes ending on a complete UTC minute")
    data = []
    for i, row in enumerate(rows):
        t = cutoff - (N - i) * MINUTE
        if (
            len(row) != 12
            or type(row[0]) is not int
            or row[0] != t
            or type(row[6]) is not int
            or row[6] != t + MINUTE - 1
        ):
            raise ValueError("Gaps, duplicates or an incomplete minute")
        o, h, l, c, v, n = [float(row[j]) for j in (1, 2, 3, 4, 5, 8)]
        if (
            not 0 < l <= min(o, c) <= max(o, c) <= h
            or v < 0
            or n < 0
            or not n.is_integer()
            or type(row[8]) is not int
        ):
            raise ValueError("Invalid price range or activity")
        data.append((c, h, l, v, n))
    arr = np.asarray(data)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite observations")
    return arr


def variation(closes):
    return np.square(np.diff(np.log(closes)) * 10000)


def realized(data, minutes_ago):
    """Use closes at origin+1 through origin+6 inclusive."""
    if type(minutes_ago) is not int or not 6 <= minutes_ago <= len(data):
        raise ValueError("Outcome is unavailable")
    first = len(data) - minutes_ago
    return float(variation(data[first : first + 6, 0]).sum())


def features(data):
    c, h, l, v, n = data.T
    returns = variation(c)
    sums = np.r_[0.0, returns.cumsum()]
    k = np.arange(max(WINDOWS), len(data))
    x = [(sums[k] - sums[k - size]) * (5 / size) for size in WINDOWS]
    for signal in ((np.log(h) - np.log(l)) * 10000, np.log1p(v), np.log1p(n)):
        cs = np.r_[0.0, signal.cumsum()]
        for size in WINDOWS[:2]:
            x.append((cs[k + 1] - cs[k + 1 - size]) / size)
    # k indexes the most recent known close. A predictor issued one minute
    # later sees no part of the five subsequent changes during training.
    train = k[:-6]
    y = sums[train + 6] - sums[train + 1]
    return np.column_stack(x), np.maximum(y, 0.0), returns


def predict(data, history, issued_before):
    x, y, r = features(data)
    decay = np.exp2(-np.arange(len(r) - 1, -1, -1) / 30)
    a = max(FLOOR, float(np.average(r, weights=decay) * 5))
    with threadpool_limits(limits=1):
        base = x[: len(y), :3]
        scale = np.maximum(base.std(axis=0), FLOOR)
        ridge = Ridge(alpha=6).fit(base / scale, y)
        linear = max(FLOOR, float(ridge.predict(x[-1:, :3] / scale)[0]))
        # Exponentiation alone targets the wrong scale for a variance mean.
        # Estimate the multiplicative residual on the training rows only.
        log_x = np.log(np.maximum(x[:, :3], FLOOR))
        log_y = np.log(y + FLOOR)
        positive = Ridge(alpha=6).fit(log_x[: len(y)], log_y)
        fitted = positive.predict(log_x[: len(y)])
        offset = np.mean(np.exp(log_y - fitted))
        log_ridge = max(FLOOR, float(np.exp(positive.predict(log_x[-1:])[0]) * offset))
        tree = HistGradientBoostingRegressor(
            loss="poisson",
            max_iter=48,
            max_leaf_nodes=7,
            min_samples_leaf=30,
            early_stopping=False,
            l2_regularization=1.0,
            random_state=92,
        ).fit(x[: len(y)], y + FLOOR)
        boosted = max(FLOOR, float(tree.predict(x[-1:])[0]))
    b = (linear + boosted) / 2
    w = precision_weight(history, issued_before)
    return (
        dict(
            ewma=a,
            ridge=linear,
            boost=boosted,
            equal=(a + linear + boosted) / 3,
            log_ridge=log_ridge,
            corrected_equal=(a + log_ridge + boosted) / 3,
            fixed=blend(a, b, 0.5),
            adaptive=blend(a, b, w),
        ),
        w,
    )


def matured(data, cutoff, pending):
    """Return labels available in this snapshot for earlier forecasts only."""
    result = {}
    for origin in pending:
        minutes, rest = divmod(cutoff - origin, MINUTE)
        if rest or origin >= cutoff:
            raise ValueError("Check snapshot order")
        if 6 <= minutes <= len(data):
            result[origin] = realized(data, minutes)
    return result


class ForwardBook:
    """Track a fixed five-minute schedule. Never backfill a missed prediction."""

    def __init__(self, first, count):
        if (
            type(first) is not int
            or first % (5 * MINUTE)
            or type(count) is not int
            or count < 1
        ):
            raise ValueError(
                "Expected a UTC five-minute boundary and positive forecast count"
            )
        self.first = first
        self.count = count
        self.slot = 0
        self.issued = {}
        self.resolved = {}
        self.missed = {}

    @property
    def cutoff(self):
        return self.first + self.slot * 5 * MINUTE

    def _history(self, labels, receipt):
        rows = []
        for origin, target in labels.items():
            issued, pred = self.issued[origin]
            if not issued < origin + MINUTE or receipt < origin + 6 * MINUTE:
                raise ValueError("Outcome clock precedes maturity or issue is late")
            rows.append(
                (
                    issued,
                    origin + 6 * MINUTE,
                    receipt,
                    target,
                    pred["ewma"],
                    (pred["ridge"] + pred["boost"]) / 2,
                )
            )
        return rows

    def prepare(self, bars, receipt):
        """Return a provisional decision. Commit it with the actual issue timestamp."""
        if (
            type(receipt) is not int
            or not self.cutoff <= receipt < self.cutoff + 5 * MINUTE
        ):
            raise ValueError("Receipt outside snapshot window")
        pending = self.issued.keys() - self.resolved.keys()
        labels = matured(bars, self.cutoff, pending)
        result = dict(
            origin=self.cutoff,
            received=receipt,
            labels={str(k): v for k, v in labels.items()},
        )
        if self.slot < self.count and receipt < self.cutoff + MINUTE:
            history = list(self.resolved.values()) + self._history(labels, receipt)
            # Millisecond clocks. Receipt precedes fitting in this call.
            result["forecast"], result["weight"] = predict(bars, history, receipt + 1)
        return result

    def commit(self, record, issued):
        """Apply one durable decision or a gap, also on recovery."""
        origin = self.cutoff
        if type(issued) is not int or record["origin"] != origin or issued < origin:
            raise ValueError("Off-schedule record")
        receipt = record.get("received", issued)
        if type(receipt) is not int or not origin <= receipt <= issued:
            raise ValueError("Invalid receipt time")
        if "error" not in record and receipt >= origin + 5 * MINUTE:
            raise ValueError("Invalid snapshot window")
        labels = {int(k): v for k, v in record.get("labels", {}).items()}
        if not labels.keys() <= self.issued.keys() - self.resolved.keys():
            raise ValueError("Missing or previously scored prediction")
        if "error" in record and (labels or "forecast" in record):
            raise ValueError("A gap cannot issue or score forecasts")
        if any(not np.isfinite(y) or y < 0 for y in labels.values()):
            raise ValueError("Invalid target")
        resolved = self._history(labels, receipt)
        if self.slot < self.count:
            forecast = record.get("forecast")
            if issued >= origin + MINUTE or forecast is None:
                self.missed[origin] = record.get("error", "late")
            else:
                if set(forecast) != {
                    "ewma",
                    "ridge",
                    "boost",
                    "equal",
                    "log_ridge",
                    "corrected_equal",
                    "fixed",
                    "adaptive",
                } or not all(np.isfinite(x) and x > 0 for x in forecast.values()):
                    raise ValueError("Incomplete or invalid prediction")
                self.issued[origin] = (issued, dict(forecast))
        elif "forecast" in record:
            raise ValueError("Forecast after collection")
        self.resolved.update(zip(labels, resolved))
        self.slot += 1

    def summary(self):
        """Paired losses on the same mature origins, including coverage."""
        from collections import Counter
        from math import fsum
        from ml_system.auto.precision_mix import loss

        def means(origins):
            if not origins:
                return None
            scores = {}
            for origin in origins:
                y = self.resolved[origin][3]
                for k, v in self.issued[origin][1].items():
                    scores.setdefault(k, []).append(loss(y, v))
            return {k: fsum(v) / len(v) for k, v in scores.items()}

        origins = sorted(self.resolved)
        days = []
        for i in range(0, self.count, 288):
            start = self.first + i * 5 * MINUTE
            included = [t for t in origins if start <= t < start + 288 * 5 * MINUTE]
            days.append(dict(start=start, n=len(included), loss=means(included)))
        return dict(
            planned=self.count,
            slots=self.slot,
            forecasts=len(self.issued),
            missed=dict(Counter(self.missed.values())),
            paired=len(origins),
            unresolved=len(self.issued) - len(origins),
            coverage=len(origins) / self.count,
            floor_hits=sum(self.issued[t][1]["ridge"] == FLOOR for t in origins),
            loss=means(origins),
            daily=days,
        )
