"""Prioritize the next full experiments from matched development predictions."""

from hashlib import sha256
from itertools import combinations, product
import json
from math import fsum, log, sqrt
from pathlib import Path
from random import Random

from .seal import encode


def _text(x):
    return isinstance(x, str) and x.strip() and x.isprintable()


def _number(x):
    return type(x) in (float, int) and -1e100 <= x <= 1e100


def _validate(data):
    fields = {"goal", "scope", "metric", "control", "split", "rows", "predictions"}
    if (
        not isinstance(data, dict)
        or set(data) != fields
        or data["scope"] != "development"
    ):
        raise ValueError("Supply only the declared development table fields")
    if not _text(data["goal"]) or data["metric"] not in ("rmse", "log_loss"):
        raise ValueError("Declare the decision and rmse or binary log_loss")
    if data["split"] not in ("ordered", "grouped"):
        raise ValueError("Specify ordered or grouped development units")
    rows, bank = data["rows"], data["predictions"]
    if not isinstance(rows, list) or not isinstance(bank, dict) or len(bank) < 2:
        raise ValueError("Expected matched rows and two or more models")
    if (
        not _text(data["control"])
        or data["control"] not in bank
        or not all(map(_text, bank))
    ):
        raise ValueError("Identify the control and name every model")
    seen, units, labels = set(), {}, []
    binary = data["metric"] == "log_loss"
    previous = None
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("Each row needs an opaque ID, block and target")
        key, unit, y = row
        if not _text(key) or not _text(unit) or key in seen or not _number(y):
            raise ValueError("Invalid row or repeated ID")
        if binary and y not in (0, 1):
            raise ValueError("Expected binary outcomes")
        if data["split"] == "ordered" and unit != previous and unit in units:
            raise ValueError("Ordered blocks must be contiguous")
        previous = unit
        seen.add(key)
        units.setdefault(unit, []).append(len(labels))
        labels.append(y)
    if len(units) < 2:
        raise ValueError("Supply at least two blocks")
    for p in bank.values():
        if not isinstance(p, list) or len(p) != len(labels) or not all(map(_number, p)):
            raise ValueError("Align all predictions and use finite numbers")
        if binary and any(not 0 < v < 1 for v in p):
            raise ValueError("Supply probabilities strictly between zero and one")
    return labels, list(units.values()), binary


def losses(binary, target, prediction):
    if binary:
        return [
            -log(p if y else 1 - p) for y, p in zip(target, prediction, strict=True)
        ]
    return [(v - y) ** 2 for y, v in zip(target, prediction, strict=True)]


def _scores(mass, counts, binary):
    """Pooled and deleted scores. Avoid cancellation on a dominant block."""
    n = sum(counts)
    total = fsum(mass)

    def value(s, k):
        return s / k if binary else sqrt(s / k)

    minus = []
    for i, v in enumerate(mass):
        s = total - v if v < total / 2 else fsum(mass[:i] + mass[i + 1 :])
        minus.append(value(s, n - counts[i]))
    return value(total, n), minus


def _signs(gains):
    """Global one-sided sign test, including all predeclared single challengers."""
    m = len(gains[0])
    rows = []
    for vector in gains:
        scale = max(map(abs, vector)) or 1
        scaled = [v / scale for v in vector]
        norm = sqrt(fsum(v * v for v in scaled)) or 1
        rows.append([v / norm for v in scaled])
    observed = max(map(fsum, rows))
    exact = m <= 12
    rng = Random(931)
    draws = (
        product((-1, 1), repeat=m)
        if exact
        else (rng.choices((-1, 1), k=m) for _ in range(4095))
    )
    count = extreme = 0 if exact else 1
    for signs in draws:
        # Keep dependence between challengers by flipping the whole block together.
        count += 1
        if any(fsum(a * b for a, b in zip(row, signs)) >= observed for row in rows):
            extreme += 1
    return dict(
        global_p=extreme / count,
        exact=exact,
        reference_count=count,
        assumption="Independent units with jointly sign-symmetric gain vectors under the global null.",
        scope="Declared individual challengers only. Excludes pairs and post-hoc experiments.",
    )


def _rank(names, control, scores, penalty):
    """Choose one untried model at a time. Price its best available partner."""
    selected = [control]
    todo = list(names)
    order = []
    while todo:
        options = []
        for name in todo:
            fits = [(name,)] + [tuple(sorted((name, k))) for k in selected]
            for fit in fits:
                raw, deleted = scores[fit]
                cost = raw + penalty * (max(deleted) - raw)
                options.append((cost, raw, len(fit), name, fit))
        cost, raw, _, name, fit = min(options)
        order.append(
            dict(
                model=name,
                partners=[k for k in fit if k != name],
                pilot_loss=raw,
                criterion=cost,
            )
        )
        todo.remove(name)
        selected.append(name)
    return order


def analyze(data, *, sign_symmetry=False):
    """No training, evaluation-set input or external access. Each row has equal weight."""
    y, units, binary = _validate(data)
    if sign_symmetry and data["split"] != "grouped":
        raise ValueError("Do not assume independent signs for ordered blocks")
    bank = data["predictions"]
    base = data["control"]
    names = sorted(k for k in bank if k != base)
    counts = list(map(len, units))
    scores, sums, changes = {}, {}, {}
    for key in sorted(bank):
        errors = losses(binary, y, bank[key])
        sums[key] = [fsum(errors[i] for i in unit) for unit in units]
        scores[key,] = _scores(sums[key], counts, binary)
    for a, b in combinations(sorted(bank), 2):
        pred = [(x + z) / 2 for x, z in zip(bank[a], bank[b])]
        errors = losses(binary, y, pred)
        scores[a, b] = _scores(
            [fsum(errors[i] for i in unit) for unit in units], counts, binary
        )
    raw, excluded = scores[base,]
    measures = {}
    for k in names:
        score, without = scores[k,]
        delta = [a - b for a, b in zip(sums[base], sums[k])]
        changes[k] = delta
        gains = [a - b for a, b in zip(excluded, without)]
        harm = [-v for v in delta if v < 0]
        positives = [v for v in delta if v > 0]
        measures[k] = dict(
            loss=score,
            gain=raw - score,
            wins=len(positives),
            losses=len(harm),
            ties=len(units) - len(positives) - len(harm),
            omission_gain=[min(gains), max(gains)],
            largest_harm_share=max(harm) / fsum(harm) if harm else None,
            worst_block=delta.index(min(delta)) + 1 if harm else None,
            reversals=sum((raw - score) * g < 0 for g in gains),
        )
    pooled = sorted(names, key=lambda k: (measures[k]["loss"], k))
    path = _rank(names, base, scores, 0.5)
    unpenalized = _rank(names, base, scores, 0)
    top = measures[pooled[0]]
    signals = []
    if top["reversals"]:
        signals.append("fragile")
    if (top["wins"] - top["losses"]) * top["gain"] < 0 or pooled[0] != path[0]["model"]:
        signals.append("conflict")
    if top["gain"] <= 0:
        signals.append("stalled")
    return dict(
        scope="Development ranking only. Retest on new units before choosing a model.",
        source=sha256(encode(data)).hexdigest(),
        metric=data["metric"],
        rows=len(y),
        blocks=len(units),
        block_rows=counts,
        split=data["split"],
        control=base,
        control_loss=raw,
        candidates=measures,
        by_loss=pooled,
        complementary=unpenalized,
        shortlist=path,
        signals=signals,
        sign_test=_signs(list(changes.values())) if sign_symmetry else None,
    )


def review(result):
    """Keep row data and block IDs local. Only review roles receive the ranking."""
    leaders = list(
        dict.fromkeys([result["by_loss"][0], result["shortlist"][0]["model"]])
    )
    return dict(
        **{
            k: result[k]
            for k in (
                "source",
                "scope",
                "metric",
                "control",
                "control_loss",
                "split",
                "rows",
                "blocks",
                "signals",
            )
        },
        approaches=len(result["candidates"]),
        leaders={k: result["candidates"][k] for k in leaders},
        by_loss=result["by_loss"][:2],
        shortlist=result["shortlist"][:2],
        question="What new test could reverse this order? Check whether the pilot preserved each mechanism. Consider alternatives outside this table.",
    )


def bind(cmds):
    p = cmds.add_parser("shortlist", help=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument(
        "--sign-symmetry",
        action="store_true",
        help="Assert joint sign symmetry and independent blocks under a prespecified global null",
    )


def main(a):
    from .team import parse

    print(
        json.dumps(
            analyze(parse(a.table), sign_symmetry=a.sign_symmetry),
            indent=2,
            allow_nan=False,
        )
    )
