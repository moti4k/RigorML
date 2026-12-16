"""Recompute published contrasts and consistency checks. No external records required."""

import json
from pathlib import Path
import math
from .m6.study import RULES, contrast, mean_scores
from .expiry.study import summarize, EVENTS


def require(condition, reason):
    if not condition:
        raise ValueError(f"Financial replay error: {reason}")


def check():
    here = Path(__file__).parent

    def load(name):
        return json.loads((here / name).read_bytes())

    report = load("m6/results.json")
    rows = report["periods"]
    require([r["round"] for r in rows] == list(range(1, 13)), "calendar")
    require(mean_scores(rows) == report["mean"], "competition means")
    for rule in ("uniform", "independent"):
        require(contrast(rows, rule) == report["against_" + rule], rule)
    ref = load("m6/reconciliation.json")
    totals = sum(v["compared"] for v in ref["periods"])
    require(totals == ref["matched"] == ref["references"] == 2423, "paper coverage")
    require(
        ref["submissions"] == totals + ref["unpaired"] and ref["active_unpaired"] == 0,
        "unpaired",
    )
    require(max(v["raw_max_abs"] for v in ref["periods"]) < 1e-14, "raw agreement")
    other = report["crypto"]
    require(
        len(other["periods"]) == 4
        and mean_scores(other["periods"].values()) == other["mean"],
        "four months",
    )
    wins = sum(r["half_joint"] < r["uniform"] for r in other["periods"].values())
    require(
        wins == other["winning_months"]
        and other["consistent"]
        == (wins >= 3 and other["mean"]["uniform"] > other["mean"]["half_joint"]),
        "spot gate",
    )
    mechanism = load("m6/mechanism.json")
    for key, means, periods in (
        ("m6", report["mean"], mechanism["quarters"]),
        ("crypto", other["mean"], list(mechanism["months"].values())),
    ):
        m = mechanism[key]
        for rule, target in (("raw", "independent"), ("joint", "joint")):
            require(
                math.isclose(m[rule], means[target], abs_tol=1e-12),
                "mechanism alignment",
            )
        require(
            math.isclose(
                m["relative"],
                sum(p["relative"] * p["n"] for p in periods) / m["n"],
                abs_tol=1e-12,
            ),
            "ablation",
        )
    seeds = load("m6/seeds.json")
    require([r["base"] for r in seeds] == list(range(5300, 6900, 100)), "seed schedule")
    exit_panel = load("expiry/results.json")
    events = exit_panel["events"]
    require(set(events) == set(EVENTS), "exit coverage")
    for event in events.values():
        tape = event["archive"]["tape"]
        require(
            tape["raw"] == tape["matched"] + tape["unpaired"]
            and tape["matched"] == event["archive"]["trades_after"],
            "trade reconciliation",
        )
        require(len(event["windows"]) == 3, "window count")
        for w in event["windows"]:
            require(
                set(w["funded"])
                == set(w["gross"])
                == set(RULES) | {"relative_independent"},
                "forecast panel",
            )
            require(
                w["boundary_events"] == 0 and w["funding_events"] > 0,
                "funding coverage",
            )
    for key, val in summarize({k: events[k] for k in EVENTS}).items():
        require(val == exit_panel[key], f"exit {key}")
    return dict(
        paper_scores=totals,
        rounds=len(rows),
        spot_months=len(other["periods"]),
        joint_wins=sum(r["joint"] < r["relative"] for r in seeds),
        exit_wins=exit_panel["wins"],
        replication=exit_panel["candidate"],
        unpaired_trade_rows=sum(
            e["archive"]["tape"]["unpaired"] for e in events.values()
        ),
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
