"""Private, optional one-step replay. Keep the receipt outside the project."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from threadpoolctl import threadpool_limits

from . import adjustment, interactions as m, seal


def _version():
    return dict(
        numpy=np.__version__,
        files={
            Path(p).name: seal.sha(p)
            for p in (m.__file__, adjustment.__file__, __file__)
        },
    )


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        keys = next(reader, [])
        if (
            keys[:2] != ["tick", "target"]
            or len(keys) < 4
            or len(set(keys)) != len(keys)
            or not all(k.strip() and k.isprintable() for k in keys)
        ):
            raise ValueError(
                "Use tick,target and two or more distinct forecast columns"
            )
        ticks, rows = [], []
        for row in reader:
            if len(row) != len(keys):
                raise ValueError("Ragged forecast row")
            tick = int(row[0])
            if ticks and tick != ticks[-1] + 1:
                raise ValueError(
                    "Keep the full consecutive clock, including missing targets"
                )
            ticks.append(tick)
            rows.append(
                [float(row[1]) if row[1].strip() else np.nan, *map(float, row[2:])]
            )
    if not ticks:
        raise ValueError("Empty forecast file")
    return keys, ticks, np.array(rows)


def _signals(f, y, p):
    # Compute past-only windows in chunks to bound the rolling graph workload.
    n, k = f.shape
    if not 2 <= p < n:
        raise ValueError("Need a full period before fitting")
    step = max(1, 2_000_000 // (k * (p + k)))
    parts = [
        m.signals(f[i : i + step + p], y[i : i + step + p], p)
        for i in range(0, n - p, step)
    ]

    def join(fields):
        if isinstance(fields[0], dict):
            return {k: join([v[k] for v in fields]) for k in fields[0]}
        return np.concatenate(fields)

    return join(parts)


def _history(keys, ticks, v):
    # Consecutive integer ticks make first tick + length sufficient for clock identity.
    digest = sha256(seal.encode([keys, ticks[0], len(ticks)]))
    digest.update(v.astype("<f8", copy=False).tobytes())
    return dict(rows=len(ticks), sha256=digest.hexdigest())


def _challenge(report):
    """Offer one possible discriminator, retaining raw observations for alternatives."""
    bad = [k for k in ("large", "rest") if report[k]["gain_sum"] < 0]
    if not bad:
        return "Try the frozen rule on a fresh period. Check whether a few events account for the gain."
    region = min(bad, key=lambda k: report[k]["gain_sum"])
    counts = report[region]["by_error"]
    if counts["wrong"] > counts["overshoot"]:
        return f"{region} lost squared error. Compare switching the step off with shrinking it. Check phase alignment."
    return f"{region} lost squared error. Test a reduced step against disabling it and against a common multiplier."


def propose(
    past, output, period, fit_end, pair=None, *, after=None, receipt=None, reason=None
):
    """Lock a hypothesis and calibrations before the next labels arrive."""
    t = process_time()
    digest = seal.sha(past)
    keys, ticks, v = _read(past)
    parent = None
    if after is not None or receipt is not None or reason is not None:
        if not (after and receipt and reason and reason.strip()):
            raise ValueError("A linked trial needs a review, its receipt and a reason")
        previous = seal.load(after, receipt)
        history = previous["history"]
        n = history["rows"]
        if _history(keys, ticks[:n], v[:n]) != history:
            raise ValueError(
                "Reuse the exact reviewed history as the prefix for the next trial"
            )
        parent = dict(
            review=receipt,
            pair=previous["report"]["pair"],
            reason=reason,
            previous_challenge=previous["next_check"],
            through=ticks[n - 1],
        )
    if not period < fit_end < len(v) or np.isfinite(v[fit_end:, 0]).sum() < 5:
        raise ValueError("Leave at least five scored selection rows after fitting")
    if pair is not None and tuple(pair) not in m.PAIRS:
        raise ValueError("Unknown direction or state")
    x = _signals(v[:, 1:], v[:, 0], period)
    y = v[period:, 0]
    end = fit_end - period
    scores = m.search(x, y, end, len(y), pairs=[tuple(pair)] if pair else None)
    a, b = min(scores, key=lambda k: (-scores[k], k))
    run = m.panel(x, y, end, (a, b))
    simple = m.choose_simple(m.loss(run, y, slice(end, None)))
    factors = adjustment.calibrate(run, y, end, len(y), period)
    ticket = dict(
        version=_version(),
        past=digest,
        parent=parent,
        period=period,
        fit_end=fit_end,
        rows=len(ticks),
        pair=[a, b],
        mechanisms=[m.DIRECTIONS[a], m.STATES[b]],
        selected_simple=simple,
        compare="Lower future MSE than additive, both parents, reversed and selected simple.",
        score=scores[a, b],
        menu=[dict(pair=list(k), gain=g) for k, g in scores.items()],
        beta=run["beta"],
        large_above=run["cutoff"],
        multipliers=factors,
        adjustment="Exploratory. Regional versus global, half, original, additive and simple.",
        cpu=process_time() - t,
    )
    if seal.sha(past) != digest:
        raise ValueError("Past file changed during search")
    return dict(
        receipt=seal.save(output, ticket),
        pair=[a, b],
        validation_gain=scores[a, b],
        status="Hypothesis only. Keep the receipt separately. No production change.",
    )


def review(past, later, ticket, expect, output):
    t = process_time()
    plan = seal.load(ticket, expect)
    if plan["version"] != _version() or seal.sha(past) != plan["past"]:
        raise ValueError("Changed fit rows or code")
    digest = seal.sha(later)
    cols, ticks, prefix = _read(past)
    names, clock, suffix = _read(later)
    if names != cols or ticks[-1] + 1 != clock[0]:
        raise ValueError("Expect the same forecasts on the directly following window")
    p = plan["period"]
    stop = len(ticks) - p
    v = np.vstack((prefix, suffix))
    data = _signals(v[:, 1:], v[:, 0], p)
    y = v[p:, 0]
    run = m.panel(data, y, plan["fit_end"] - p, plan["pair"])
    if not np.allclose(
        [run["cutoff"], run["beta"]],
        [plan["large_above"], plan["beta"]],
        rtol=1e-8,
        atol=1e-12,
    ):
        raise ValueError("Prefix fit no longer reproduces")
    run["cutoff"] = plan["large_above"]
    arms = run["arms"]
    arms.update(
        adjustment.apply(run, plan["multipliers"]), simple=arms[plan["selected_simple"]]
    )
    report = m.diagnose(run, y, slice(stop, None))
    losses = report["mse"]
    if seal.sha(past) != plan["past"] or seal.sha(later) != digest:
        raise ValueError("Forecast inputs changed during review")
    rows = []
    for i, tick in enumerate(clock, start=stop):
        delta = float(arms["joint"][i] - arms["add"][i])
        observed = bool(np.isfinite(y[i]))
        error = float(y[i] - arms["add"][i]) if observed else None
        gain = delta * (2 * error - delta) if observed else None
        rows.append(
            dict(
                tick=tick,
                add=float(arms["add"][i]),
                step=delta,
                large=abs(delta) > run["cutoff"],
                signed_error=error,
                gain=gain,
            )
        )
    result = dict(
        hypothesis=expect,
        history=_history(cols, ticks + clock, v),
        parent=plan["parent"],
        next_check=_challenge(report),
        later=digest,
        report=report,
        events=rows,
        beats_controls=all(
            losses["joint"] < losses[k]
            for k in ("direction", "state", "add", "reverse", "simple")
        ),
        regional_beats_controls=all(
            losses["regional"] < losses[k]
            for k in ("global", "half", "add", "joint", "simple")
        ),
        cpu=process_time() - t,
    )
    return dict(
        receipt=seal.save(output, result),
        **{k: v for k, v in result.items() if k != "events"},
    )


def bind(cmds):
    p = cmds.add_parser(
        "interact",
        help="Test whether a prior miss is predictable in a new forecast regime",
    )
    subs = p.add_subparsers(dest="step", required=True)
    s = subs.add_parser("propose", help="Lock a mechanism on an earlier forecast CSV")
    s.add_argument("past", type=Path)
    s.add_argument("ticket", type=Path)
    s.add_argument("--period", type=int, required=True)
    s.add_argument(
        "--fit-end", type=int, required=True, help="Fit row count including warmup"
    )
    s.add_argument("--pair", nargs=2, metavar=("DIRECTION", "STATE"))
    s.add_argument("--after", type=Path, help="Link to a prior review on this clock")
    s.add_argument("--after-receipt")
    s.add_argument("--reason", help="What changed and what should happen next?")
    r = subs.add_parser(
        "review", help="Link a frozen hypothesis to the errors on a later CSV"
    )
    for name in ("past", "later", "ticket", "output"):
        r.add_argument(name, type=Path)
    r.add_argument("--expect", required=True)


def main(a):
    with threadpool_limits(limits=1):
        try:
            if a.step == "propose":
                result = propose(
                    a.past,
                    a.ticket,
                    a.period,
                    a.fit_end,
                    a.pair,
                    after=a.after,
                    receipt=a.after_receipt,
                    reason=a.reason,
                )
            else:
                result = review(a.past, a.later, a.ticket, a.expect, a.output)
        except csv.Error as e:
            raise ValueError("Invalid CSV") from e
    print(json.dumps(result, indent=2, allow_nan=False))
