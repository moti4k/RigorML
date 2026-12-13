"""Fixed spot rules. Long-only, complete 24/7 daily closes in a common numeraire."""
import calendar
import csv
from datetime import date, timedelta
from math import ceil, fsum, isfinite, sqrt
from random import Random
from statistics import stdev


def load_csv(stream):
    reader = csv.reader(stream)
    header = next(reader, [])
    if (len(header) < 4 or header[0] != "date" or len(set(header)) != len(header)
            or not all(n.strip() and n == n.strip() for n in header)):
        raise ValueError("Provide date and at least three distinct symbol columns")
    dates, values = [], []
    for row in reader:
        if len(row) != len(header):
            raise ValueError("Incomplete price row")
        dates.append(date.fromisoformat(row[0]))
        values.append([float(x) for x in row[1:]])
    return dates, header[1:], values


def check(dates, names, prices, start):
    if (len(names) < 3 or len(set(names)) != len(names)
            or len(prices) != len(dates) or start not in dates):
        raise ValueError("Invalid universe, start or dimensions")
    for i, (d, row) in enumerate(zip(dates, prices, strict=True)):
        if i and d != dates[i - 1] + timedelta(days=1):
            raise ValueError("Use complete ordered daily closes. Do not pad missing sessions.")
        if len(row) != len(names) or not all(isfinite(x) and x > 0 for x in row):
            raise ValueError("Missing or invalid close")
    first = dates.index(start)
    if first < 52 or len(dates) - first < 90:
        raise ValueError("Need at least 52 warm-up days and 90 evaluation days")
    return first


def rules(window, names):
    """The interface receives exactly 50 past closes, including the decision day."""
    if len(window) != 50:
        raise ValueError("Expected 50 closes")
    n = len(names)
    above, inverse, long, short = [], [], [], []
    for x in zip(*window, strict=True):
        above.append(float(x[-1] > fsum(x) / 50))
        sigma = stdev(x[t] / x[t-1] - 1 for t in range(20, 50)) * sqrt(365)
        if not isfinite(sigma) or sigma <= 0:
            raise ValueError("Degenerate volatility window. Check stale prices.")
        inverse.append(1 / sigma)
        long.append(x[-1] / x[-22])
        short.append(x[-1] / x[-8])

    def two(scores):
        selected = sorted(range(n), key=lambda i: (scores[i], names[i]))[:2]
        return [0.5 if i in selected else 0. for i in range(n)]

    cap = [min(1.0, 0.4 * x) / n for x in inverse]
    return dict(trend=[x / n for x in above], cap=cap,
                trend_cap=[b * c for b, c in zip(above, cap, strict=True)],
                momentum=two([-x for x in long]), reversal=two(short),
                inverse_vol=[x / fsum(inverse) for x in inverse])


def simulate(targets, moves, cost_bp):
    """Weights as fractions of equity *after* entry costs. Liquidate on last day."""
    if not targets or not 0 <= cost_bp <= 100:
        raise ValueError("Check targets or cost")
    fee = cost_bp / 10000
    held = [0.] * len(targets[0])
    returns, turnover = [], 0.
    for i, (weights, ratios) in enumerate(zip(targets, moves, strict=True)):
        if (not all(isfinite(w) and w >= 0 for w in weights) or fsum(weights) > 1 + 1e-12
                or not all(isfinite(r) and r > 0 for r in ratios)):
            raise ValueError("Invalid allocation or price ratio")
        # A proportional transaction fee makes post-cost capital q implicit.
        # This map contracts by at most fee * sum(weights).
        q = 1.
        for _ in range(12):
            traded = fsum(abs(q * w - h) for w, h in zip(weights, held, strict=True))
            after = 1 - fee * traded
            if abs(q - after) < 1e-15:
                q = after
                break
            q = after
        else:
            raise ArithmeticError("Rebalance failed")
        new = [q * w * r for w, r in zip(weights, ratios, strict=True)]
        value = q * (1 - fsum(weights)) + fsum(new)
        turnover += traded
        if i == len(targets) - 1:
            turnover += fsum(new)
            value -= fee * fsum(new)
        returns.append(value - 1)
        held = [x / value for x in new]
    return returns, turnover


def simultaneous(series):
    """Centered max-statistic over paired daily differences, same dates in each draw."""
    n = len(next(iter(series.values())))
    if n < 90 or not all(len(v) == n and all(map(isfinite, v)) for v in series.values()):
        raise ValueError("Incomplete daily differences")
    rng = Random(93)
    length = 30
    avg = {a: fsum(d) / n for a, d in series.items()}
    full, last = {}, {}
    for a, seq in series.items():
        centered = [x - avg[a] for x in seq] * 2
        full[a] = [fsum(centered[i:i+length]) for i in range(n)]
        k = (n - 1) % length + 1
        last[a] = [fsum(centered[i:i+k]) for i in range(n)]
    maxima = []
    for _ in range(2000):
        indices = [rng.randrange(n) for _ in range(ceil(n / length))]
        maxima.append(max((fsum(full[a][i] for i in indices[:-1]) + last[a][indices[-1]]) / n
                          for a in series))
    quantile = sorted(maxima)[1899]
    return {a: dict(mean_bp=avg[a] * 10000, lower95_bp=(avg[a] - quantile) * 10000) for a in series}


def summarize(seq):
    wealth, peak, dd = 1., 1., 0.
    for r in seq:
        wealth *= 1 + r
        peak = max(wealth, peak)
        dd = max(dd, 1 - wealth / peak)
    return dict(compounded=wealth - 1, max_drawdown=dd, mean_bp=10000 * fsum(seq) / len(seq))


def evaluate(dates, names, prices, start):
    first = check(dates, names, prices, start)
    moves = [[x / y for x, y in zip(prices[i], prices[i - 1], strict=True)]
             for i in range(first, len(dates))]
    n = len(names)
    clock = dates[first:]
    years = sorted({d.year for d in clock})
    report = dict(assets=names, start=start.isoformat(), end=clock[-1].isoformat(),
                  observations=len(clock), scenarios={})
    pairs = {}
    bank = [rules(prices[t - 49:t + 1], names) for t in range(first - 3, len(prices) - 2)]
    for lag in (1, 2):
        # Return ending i is earned by weights traded at i-1, decided at i-1-lag.
        signals = bank[2-lag:2-lag+len(clock)]
        targets = {a: [r[a] for r in signals] for a in signals[0]}
        targets.update(equal=[[1 / n] * n] * len(clock), cash=[[0.] * n] * len(clock))
        for cost in (0, 10, 25):
            table = {}
            report["scenarios"][f"lag{lag}_{cost}bp"] = table
            for arm, schedule in targets.items():
                actual, turn = simulate(schedule, moves, cost)
                matched = [[fsum(w) / n] * n for w in schedule]
                counter, match_turn = simulate(matched, moves, cost)
                delta = [x - y for x, y in zip(actual, counter, strict=True)]
                if lag == 1 and cost == 10 and arm in signals[0]:
                    pairs[arm] = delta
                splits = {}
                for year in years:
                    part = [r for d, r in zip(clock, delta, strict=True) if d.year == year]
                    splits[str(year)] = dict(days=len(part), excess_bp=10000 * fsum(part) / len(part))
                table[arm] = dict(**summarize(actual), turnover=turn, matched_turnover=match_turn,
                                  target_exposure=fsum(map(fsum, schedule)) / len(clock),
                                  matched_compounded=summarize(counter)["compounded"],
                                  excess_bp=10000 * fsum(delta) / len(delta), calendar=splits)
    report["family"] = screen(report, pairs)
    return report, pairs


def screen(report, pairs):
    stats = simultaneous(pairs)
    for arm, values in stats.items():
        base = report["scenarios"]["lag1_10bp"][arm]
        stressed = report["scenarios"]["lag2_25bp"][arm]
        positive = sum(y["excess_bp"] > 0 and y["days"] == 365 + calendar.isleap(int(year))
                       for year, y in base["calendar"].items())
        values.update(positive_years=positive, stressed_bp=stressed["excess_bp"],
                      passed=values["lower95_bp"] > 0 and positive >= 3 and stressed["excess_bp"] > 0)
    return stats
