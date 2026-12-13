"""Paired probabilistic forecasts on a complete, non-overlapping spot panel."""
from datetime import datetime, timezone
from math import ceil, isfinite
from random import Random
from statistics import mean


def number(x, low=None, high=None):
    if (type(x) not in (int, float) or not isfinite(x)
            or (low is not None and x < low) or (high is not None and x > high)):
        raise ValueError(f"Invalid finite numeric value {x!r}")
    return x


def utc(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("Timestamps must include timezone")
    return dt.astimezone(timezone.utc)


def validate(panel):
    assets = panel["universe"]
    rows = panel["rounds"]
    if (not assets or len(assets) != len(set(assets))
            or not all(isinstance(a, str) and a.strip() for a in assets)):
        raise ValueError("Require one distinct name per asset")
    if len(rows) < 6:
        raise ValueError("Need at least six dates for blocks of three")
    methods = set(rows[0]["p"])
    if (len(methods) < 2 or not all(isinstance(m, str) and m.strip() for m in methods)
            or methods.intersection({"cash", "equal"})):
        raise ValueError("Provide two or more methods. cash and equal are reserved.")
    for m in ("control", "candidate"):
        if panel[m] not in methods:
            raise ValueError("Declare methods to compare")
    if panel["control"] == panel["candidate"]:
        raise ValueError("Duplicate comparison")
    previous = None
    for row in rows:
        t, d, a, b, x, y = [utc(row[k]) for k in (
            "available", "decision", "entry", "late_entry", "exit", "late_exit")]
        if not (t <= d < a < b < x < y and b - a == y - x):
            raise ValueError("Check availability, decision, execution order and delay")
        if previous is not None and d <= previous:
            raise ValueError("Unsorted or overlapping observations")
        previous = y
        if set(row["p"]) != methods:
            raise ValueError("Methods must forecast the same dates")
        for table in (row["return"], row["late_return"], *row["p"].values()):
            if set(table) != set(assets):
                raise ValueError("Panel has a missing or unexpected symbol")
        for a in assets:
            for field in ("return", "late_return"):
                number(row[field][a], -1)
            for m in methods:
                number(row["p"][m][a], 0, 1)
    return sorted(methods)


def blocks(deltas):
    """Keep simultaneous markets together. Fixed three-round circular blocks."""
    n = len(deltas)
    rng = Random(91)
    boot = []
    for _ in range(4000):
        starts = [rng.randrange(n) for _ in range(ceil(n / 3))]
        sample = [deltas[(s + offset) % n] for s in starts for offset in range(3)]
        boot.append(sum(sample[:n]) / n)
    boot.sort()
    return dict(mean=mean(deltas), interval95=[boot[99], boot[3899]],
                better=sum(d < 0 for d in deltas), worse=sum(d > 0 for d in deltas),
                ties=deltas.count(0))


def capital(pnl):
    """Compound fixed fraction slots. Include cash before the first date."""
    wealth = peak = 1.0
    worst = 0.0
    for delta in pnl:
        wealth *= 1 + delta
        peak = max(wealth, peak)
        worst = min(worst, wealth / peak - 1)
    return dict(compounded=wealth - 1, max_round_drawdown=-worst, mean_round=mean(pnl))


def replay(returns, exposure, cost):
    # With one unit of cash buy 1 / (price * (1 + fee)) units and charge the
    # exit fee on actual exit notional. Keep every unused slot in cash.
    fee = cost / 10000
    pnl, matched = [], []
    for gross, active in zip(returns, exposure, strict=True):
        net = [(1 + r) * (1 - fee) / (1 + fee) - 1 for r in gross]
        pnl.append(mean(x * w for x, w in zip(net, active, strict=True)))
        matched.append(mean(net) * mean(active))
    return dict(**capital(pnl), matched_compounded=capital(matched)["compounded"],
                excess_mean_round=mean(pnl) - mean(matched))


def evaluate(panel):
    methods = validate(panel)
    rows, assets = panel["rounds"], panel["universe"]
    threshold = number(panel["threshold"], 0, 1)
    costs = panel["cost_bp"]
    if not costs or any(type(c) is not int or c < 0 or c >= 10000 for c in costs) or len(set(costs)) != len(costs):
        raise ValueError("Supply unique integer one-way costs in [0,10000) bp")
    total = len(rows) * len(assets)
    ret = {k: [[r[k][a] for a in assets] for r in rows] for k in ("return", "late_return")}
    actual = [[int(v > 0) for v in group] for group in ret["return"]]
    report = dict(rounds=len(rows), observations=total, positive=sum(map(sum, actual)),
                  threshold=threshold, scoring={}, scenarios={})
    losses, position = {}, {}
    for method in methods:
        probs = [[r["p"][method][a] for a in assets] for r in rows]
        errors = [mean((p - y) ** 2 for p, y in zip(group, labels, strict=True))
                  for group, labels in zip(probs, actual, strict=True)]
        losses[method] = errors
        position[method] = [[int(p >= threshold) for p in group] for group in probs]
        n = sum(map(sum, position[method]))
        report["scoring"][method] = dict(brier=mean(errors), mean_probability=mean(map(mean, probs)),
                                         entries=n, coverage=n / total)
    for name in ("equal", "cash"):
        position[name] = [[int(name == "equal")] * len(assets) for _ in rows]
    candidate, control = panel["candidate"], panel["control"]
    deltas = [v - c for v, c in zip(losses[candidate], losses[control], strict=True)]
    report["paired_brier"] = dict(candidate=candidate, control=control, **blocks(deltas))
    for which in ret:
        for cost in costs:
            label = f"{which}_{cost}bp"
            report["scenarios"][label] = {m: replay(ret[which], w, cost) for m, w in position.items()}
    return report
