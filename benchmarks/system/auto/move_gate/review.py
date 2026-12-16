"""Reconcile development choices, sealed action clocks and quote costs offline."""

import json
from pathlib import Path
import sys
import numpy as np

from ml_system.auto import market, seal
from ml_system.studio.study import projection

HERE = Path(__file__).parent
CARD = HERE.parents[3] / "examples/auto/market-moves.json"


def evaluate(detail, audit, cfg):
    names = detail["method_order"]
    if names != list(market.menu(json.loads(CARD.read_bytes())["market_methods"])):
        raise ValueError("Unexpected comparison set")
    check = market.select(detail["checks"], cfg, names)
    if any(check[k] != detail[k] for k in check):
        raise ValueError("Inconsistent development decision")
    rows = audit["sessions"]
    if len(rows) != 4 or len(detail["checks"]) != 2 or len(detail["training"]) != 3:
        raise ValueError("Incomplete panel")
    for row in rows + detail["checks"]:
        if (
            row["matched"] + row["insufficient_size"] + row["unknown_clock"]
            != row["history"]
        ):
            raise ValueError("Unaccounted clocks")
        if set(row["scores"]) != set(names):
            raise ValueError("Missing competitor")
    scores = market.aggregate(rows, names)
    if scores != audit["scores"]:
        raise ValueError("Audit aggregates differ")
    primary = scores["hurdle"]
    comparisons = {}
    for key in ["constant_gate", "split_sign", "tree128", "tree", "flat"]:
        gains = [
            r["scores"]["hurdle"]["net_bps"] - r["scores"][key]["net_bps"] for r in rows
        ]
        comparisons[key] = dict(by_file=gains, mean=float(np.mean(gains)))
    passed = primary["positive_sessions"] >= 3 and all(
        v["mean"] > 0 for v in comparisons.values()
    )
    return dict(passed=passed, gains=comparisons)


def collect(root):
    view = projection(root)
    if view["status"] != "complete" or view["pick"] != "search":
        raise ValueError("Expected a complete study")
    run = root / view["folder"] / "run"
    choice = seal.load(run / "choice.json", view["receipt"])
    card = json.loads(CARD.read_bytes())
    if (
        not 0 < choice["card"]["seconds"] <= card["seconds"]
        or dict(choice["card"], seconds=card["seconds"]) != card
    ):
        raise ValueError("Changed card")
    if (
        choice["effort"]["mode"] != "quality"
        or seal.sha(run / "actions.npz") != choice["actions"]
    ):
        raise ValueError("Unexpected depth or changed actions")
    summary = json.loads((run / "summary.json").read_bytes())
    result = evaluate(choice["detail"], summary["audit"], card["contract"])
    return dict(
        plan=seal.sha(HERE / "PLAN.md"),
        card=seal.sha(CARD),
        data=choice["data"],
        actions=choice["actions"],
        ticket=view["receipt"],
        search_seconds=choice["seconds"],
        selected=summary["selected"],
        detail=choice["detail"],
        audit=summary["audit"],
        test=result,
    )


if __name__ == "__main__":
    print(seal.encode(collect(Path(sys.argv[1]))).decode().strip())
