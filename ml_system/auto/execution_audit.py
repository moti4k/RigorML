"""Reconcile binary buys, forecast quality and total cash across execution states."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path


STATES = {"filled", "no_fill", "local_block", "missing_depth", "unknown"}
PRICES = {"cap", "decision_unit_cost", "arrival_unit_cost"}
CASH = {"shares", "principal", "fee"}
FIELDS = {"id", "market", "block", "side", "winner", "state", "forecast", "reference"}
CLOCKS = {"available_ms", "decision_ms", "resolved_ms"}


def require(test, message):
    if not test:
        raise ValueError(message)


def number(x):
    return type(x) in (float, int) and abs(x) < 1e100 and isfinite(x)


def binary(x):
    return type(x) is int and x in (0, 1)


def validate(data):
    require(
        isinstance(data, dict)
        and set(data) == {"mode", "scope", "reference_kind", "expected_count", "rows"},
        "Expected mode, scope, reference_kind, expected_count and rows",
    )
    require(data["mode"] in ("ledger", "replay"), "Separate ledger and replay")
    require(data["scope"] in ("all_intents", "fills_only"), "Unknown scope")
    require(data["reference_kind"] in ("ask", "mid", "print"), "Unknown reference")
    rows = data["rows"]
    require(
        isinstance(rows, list)
        and rows
        and type(data["expected_count"]) is int
        and len(rows) == data["expected_count"],
        "Missing or extra rows",
    )
    seen, markets = set(), {}
    for i, r in enumerate(rows):
        prefix = f"Row {i + 1} "
        require(
            isinstance(r, dict)
            and FIELDS <= r.keys()
            and not r.keys() - FIELDS - CLOCKS - CASH - PRICES - {"ledger_net"},
            prefix + "has missing or unexpected fields",
        )
        for key in ("id", "market", "block"):
            require(
                type(r[key]) is str and r[key].strip() == r[key] and r[key],
                prefix + "needs nonempty identifiers",
            )
        require(r["id"] not in seen, prefix + "duplicates an attempt")
        seen.add(r["id"])
        require(
            binary(r["side"]) and (r["winner"] is None or binary(r["winner"])),
            prefix + "needs binary side and binary or pending winner",
        )
        for key in ("forecast", "reference"):
            require(number(r[key]) and 0 <= r[key] <= 1, prefix + "invalid probability")
        if PRICES & r.keys():
            require(
                PRICES <= r.keys() and number(r["cap"]) and 0 < r["cap"] <= 1,
                prefix + "invalid all-in cap",
            )
            for key in ("decision_unit_cost", "arrival_unit_cost"):
                require(
                    r[key] is None or (number(r[key]) and r[key] > 0),
                    prefix + "invalid unit cost",
                )
        if CLOCKS & r.keys():
            require(
                all(
                    type(r.get(k)) is int and r[k] >= 0
                    for k in ("available_ms", "decision_ms")
                )
                and r["available_ms"] <= r["decision_ms"],
                prefix + "invalid input clock",
            )
            if r["winner"] is not None:
                require(
                    type(r.get("resolved_ms")) is int
                    and r["decision_ms"] < r["resolved_ms"],
                    prefix + "decision must precede settlement",
                )
            else:
                require(
                    r.get("resolved_ms") is None, prefix + "pending resolution mismatch"
                )
        context = (r["winner"], r["block"], r.get("resolved_ms"))
        require(
            markets.setdefault(r["market"], context) == context,
            prefix + "inconsistent market settlement or block",
        )
        state = r["state"]
        require(type(state) is str and state in STATES, prefix + "unknown state")
        if state != "filled":
            require(
                data["scope"] == "all_intents"
                and not (CASH | {"ledger_net"}) & r.keys(),
                prefix + "unfilled rows cannot supply cash or enter fills_only",
            )
            continue
        require(
            all(number(r.get(k)) for k in CASH)
            and 0 < r["principal"] <= r["shares"]
            and r["fee"] >= 0,
            prefix + "invalid fill economics",
        )
        if "ledger_net" in r:
            require(
                data["mode"] == "ledger"
                and number(r["ledger_net"])
                and r["winner"] is not None
                and isclose(r["ledger_net"], result(r), rel_tol=0, abs_tol=1e-6),
                prefix + "ledger net does not reconcile",
            )
    return rows


def cost(r):
    return r["principal"] + r["fee"]


def result(r):
    require(r["winner"] is not None, "Pending payout")
    return r["shares"] * (r["winner"] == r["side"]) - cost(r)


def quality(rows, weighted=False):
    known = [r for r in rows if r["winner"] is not None]
    weights = [r["shares"] if weighted else 1 for r in known]
    total = fsum(weights)
    out = {"rows": len(rows), "resolved": len(known), "weight": total}
    if not known:
        return out
    y = [int(r["winner"] == r["side"]) for r in known]

    def mean(values):
        return fsum(w * v for w, v in zip(weights, values, strict=True)) / total

    out["observed"] = mean(y)
    for k in ("forecast", "reference"):
        out[k] = mean(r[k] for r in known)
        out[k + "_brier"] = mean((r[k] - v) ** 2 for r, v in zip(known, y, strict=True))
    out["brier_delta"] = out["forecast_brier"] - out["reference_brier"]
    return out


def attribution(rows):
    if not rows:
        return None
    edge = fsum(r["shares"] * (r["forecast"] - r["reference"]) for r in rows)
    price = fsum(r["shares"] * r["reference"] - r["principal"] for r in rows)
    fees = fsum(r["fee"] for r in rows)
    residual = fsum(
        r["shares"] * ((r["side"] == r["winner"]) - r["forecast"]) for r in rows
    )
    net = fsum(map(result, rows))
    require(
        isclose(fsum([edge, price, -fees, residual]), net, abs_tol=1e-7, rel_tol=1e-10),
        "Cash terms do not reconcile",
    )
    return dict(
        fills=len(rows),
        gross_forecast_edge=edge,
        price_vs_reference=price,
        fees=fees,
        forecast_net_at_fills=edge + price - fees,
        outcome_residual=residual,
        net=net,
        ledger_net_checks=sum("ledger_net" in r for r in rows),
    )


def inventory(rows):
    # A matched pair pays one unit. Allocate cost pro rata within each side.
    groups = defaultdict(list)
    for r in rows:
        groups[r["market"]].append(r)
    pairs, locked, lower, upper, settled, leftover = [], [], [], [], [], []
    blocks = defaultdict(list)
    pending = 0
    for group in groups.values():
        q, spend = [], []
        for side in (0, 1):
            leg = [r for r in group if r["side"] == side]
            q.append(fsum(r["shares"] for r in leg))
            spend.append(fsum(map(cost, leg)))
        pair = min(q)
        locked_net = pair * (1 - fsum(c / n for c, n in zip(spend, q) if n))
        pairs.append(pair)
        locked.append(locked_net)
        low, high = min(q) - fsum(spend), max(q) - fsum(spend)
        if group[0]["winner"] is None:
            pending += 1
        else:
            low = high = fsum(map(result, group))
            settled.append(low)
            leftover.append(low - locked_net)
            blocks[group[0]["block"]].append(low)
        lower.append(low)
        upper.append(high)
    out = dict(
        markets=len(groups),
        pending_markets=pending,
        paired_shares=fsum(pairs),
        paired_net_all_fills=fsum(locked),
        filled_net_lower=fsum(lower) if rows else None,
        filled_net_upper=fsum(upper) if rows else None,
    )
    if settled:
        winners = sorted((n for n in settled if n > 0), reverse=True)
        net = fsum(settled)
        out.update(
            settled_net=net,
            settled_paired_net=net - fsum(leftover),
            settled_residual_net=fsum(leftover),
            positive_markets=len(winners),
            without_best_market=net - fsum(winners[:1]),
            without_best_three=net - fsum(winners[:3]),
            settled_blocks=len(blocks),
            worst_leave_one_block_out=(
                net - max(map(fsum, blocks.values())) if len(blocks) > 1 else None
            ),
        )
    return out


def price_checks(rows):
    # First-unit feasibility only. Queue priority and available quantity can differ.
    groups = defaultdict(Counter)
    for r in rows:
        if "cap" not in r:
            key = "not_supplied"
        elif r["decision_unit_cost"] is None or r["arrival_unit_cost"] is None:
            key = "missing_price"
        else:
            before = r["decision_unit_cost"] <= r["cap"]
            after = r["arrival_unit_cost"] <= r["cap"]
            key = {
                (True, True): "within_both",
                (False, False): "above_both",
                (True, False): "moved_out",
                (False, True): "moved_in",
            }[before, after]
        groups[key][r["state"]] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(groups.items())}


def sensitivity(fills):
    # Ratios of sums, reweighted from scratch after each whole block is removed.
    blocks = defaultdict(list)
    for r in fills:
        error = (r["forecast"] - (r["side"] == r["winner"])) ** 2
        base = (r["reference"] - (r["side"] == r["winner"])) ** 2
        blocks[r["block"]].append((error - base, r["shares"]))
    if len(blocks) < 2:
        return None
    stats = [
        (
            len(b),
            fsum(x for x, _ in b),
            fsum(w for _, w in b),
            fsum(x * w for x, w in b),
        )
        for b in blocks.values()
    ]
    n, d, q, wd = map(fsum, zip(*stats))
    ordinary, weighted = [], []
    for m, diff, shares, wdiff in stats:
        ordinary.append((d - diff) / (n - m))
        require(q > shares, "Share weights too imbalanced for block sensitivity")
        weighted.append((wd - wdiff) / (q - shares))
    return dict(
        blocks=len(blocks),
        brier_delta_range=[min(ordinary), max(ordinary)],
        share_brier_delta_range=[min(weighted), max(weighted)],
    )


def audit(data):
    rows = validate(data)
    states = Counter(r["state"] for r in rows)
    fills = [r for r in rows if r["state"] == "filled"]
    resolved = [r for r in fills if r["winner"] is not None]
    inv = inventory(fills)
    limitations = []
    if data["scope"] == "fills_only":
        limitations.append("selected_fills_only")
    if states["missing_depth"] or states["unknown"]:
        limitations.append("execution_unobserved")
    if inv["pending_markets"]:
        limitations.append("payout_pending")
    eligible = not limitations
    checked = sum("available_ms" in r for r in rows)
    if checked < len(rows):
        limitations.append("incomplete_input_clocks")
    if data["mode"] == "replay":
        limitations.append("simulated_execution")
    if data["reference_kind"] != "ask":
        limitations.append("reference_not_executable_ask")
    if not fills:
        limitations.append("no_observed_fills")
    supplied, matched, exposure = quality(rows), quality(fills), quality(fills, True)
    warnings = []
    if resolved:
        if supplied["brier_delta"] * matched["brier_delta"] < 0:
            warnings.append("brier_rank_reverses_on_fills")
        if matched["brier_delta"] * exposure["brier_delta"] < 0:
            warnings.append("brier_rank_reverses_by_shares")
        if inv["settled_paired_net"] > 0 and inv["settled_net"] <= 0:
            warnings.append("profitable_pairs_hide_total_loss")
        if inv["settled_net"] > 0 and inv["without_best_market"] <= 0:
            warnings.append("net_depends_on_best_market")
    return dict(
        schema="binary_execution_audit_v1",
        warnings=warnings,
        mode=data["mode"],
        scope=data["scope"],
        reference_kind=data["reference_kind"],
        attempts=len(rows),
        markets=len({r["market"] for r in rows}),
        clock_checks=checked,
        states=dict(sorted(states.items())),
        limitations=limitations,
        first_unit_vs_cap=price_checks(rows),
        quality={
            "supplied": supplied,
            "filled": matched,
            "filled_weighted_by_shares": exposure,
            "filled_leave_one_block_out": sensitivity(resolved),
            "by_state": {
                s: quality([r for r in rows if r["state"] == s]) for s in sorted(states)
            },
        },
        settled_attribution=attribution(resolved),
        inventory=inv,
        supplied_complete_net=fsum(map(result, resolved)) if eligible else None,
        live_authority=False,
    )


def unique(pairs):
    require(len(dict(pairs)) == len(pairs), "Duplicate JSON key")
    return dict(pairs)


def bind(cmds):
    p = cmds.add_parser("execution-audit", help=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--expect", help="Expected SHA256 of the input bytes")


def main(args):
    raw = args.file.read_bytes()
    receipt = sha256(raw).hexdigest()
    if args.expect is not None:
        require(receipt == args.expect, "Input hash differs")
    report = audit(json.loads(raw, object_pairs_hook=unique))
    print(json.dumps(dict(report, input_sha256=receipt), indent=2, allow_nan=False))
