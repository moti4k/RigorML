"""Distinguish midpoint predictability, execution assumptions and evidence scope."""

import json
from pathlib import Path
from statistics import mean

from . import project

LEVELS = {
    "E0": "A claim without an inspectable implementation",
    "E1": "Source and an explicit rule",
    "E2": "Reproducible simulation, possibly previously inspected dates",
    "E3": "Locked evaluation on previously unseen later data with costs",
    "E4": "Independently verifiable real fills",
    "E5": "Independently confirmed history of real outcomes",
}


def summarize(audit, cfg, selected, method=None, *, unseen=False):
    """For a fixed direction array, costs are affine in the fee per side."""
    key = method or selected
    if key not in audit["scores"]:
        raise ValueError("Method absent from this audit")
    rows = [s["scores"][key] for s in audit["sessions"]]
    fee, stress = cfg["fee_bps"], cfg["stress_fee_bps"]
    if not rows or stress <= fee:
        raise ValueError("Need distinct cost points on common clocks")
    gross = mean(r["gross_bps"] for r in rows)
    net = mean(r["net_bps"] for r in rows)
    sensitivity = mean((r["net_bps"] - r["stress_fee_bps"]) / (stress - fee) for r in rows)
    if abs(gross - fee * sensitivity - net) > 1e-8:
        raise ValueError("Inconsistent cost curve")
    cutoff = gross / sensitivity if sensitivity > 1e-12 else None
    status = (
        "inactive"
        if cutoff is None
        else "negative even without fees"
        if cutoff < 0
        else "no margin at base fee"
        if net <= 0
        else "fails stress"
        if any(r["stress_fee_bps"] <= 0 or r["late_net_bps"] <= 0 for r in rows)
        else "positive under modeled stresses"
    )
    return dict(
        method=key,
        locked_decision=selected,
        scope="primary" if method is None else "diagnostic",
        matched=audit["matched"],
        scheduled=audit["scheduled"],
        actions=sum(r["actions"] for r in rows),
        unresolved=sum(r["unresolved"] for r in rows),
        sessions=len(rows),
        positive_sessions=sum(r["net_bps"] > 0 for r in rows),
        mid_bps=mean(r["midpoint_bps"] for r in rows),
        gross_bps=gross,
        net_bps=net,
        late_net_bps=mean(r["late_net_bps"] for r in rows),
        fee_stress_bps=mean(r["stress_fee_bps"] for r in rows),
        fixed_action_break_even_fee_bps=cutoff,
        assessment=status,
        simulation_only=True,
        evidence_ceiling="E3 conditional on operator declaration"
        if unseen and method is None and fee > 0 and cfg["delay_ms"] > 0
        else "E2",
        assumptions="Equal session means. Fixed actions on observable quotes. No inference about actual fills, impact, financing or returns.",
        rules=LEVELS,
    )


def bind(cmds):
    t = cmds.add_parser(
        "friction", help="Verify a market project and examine cost sensitivity on identical decisions"
    )
    for x in ("root", "data", "card"):
        t.add_argument(x, type=Path)
    t.add_argument("--expect", required=True)
    t.add_argument("--method", help="Inspect a diagnostic instead of the primary choice")
    t.add_argument(
        "--unseen",
        action="store_true",
        help="Declare that decisions were locked before seeing untouched periods",
    )


def main(a):
    card = json.loads(a.card.read_bytes())
    if card["domain"] != "market":
        raise ValueError("Use a market project")
    v = project.verify(a.root, a.data, card, a.expect)
    result = summarize(v["audit"], card["contract"], v["selected"], a.method, unseen=a.unseen)
    print(json.dumps(dict(receipt=a.expect, **result), allow_nan=False, indent=2))
