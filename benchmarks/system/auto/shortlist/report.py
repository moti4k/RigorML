"""Recompute the cost and opportunity loss for every frozen shortlist."""

import argparse
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from statistics import mean, median
from ml_system.auto import seal, refit_choice


def compare(x, y):
    return (
        "tie" if isclose(x, y, rel_tol=1e-10, abs_tol=0) else "win" if x < y else "loss"
    )


def verified(pilot_path, decision_path, audit_path, expected):
    audit = seal.load(audit_path, expected)
    decisions = seal.load(decision_path, audit["parent"])
    pilot = seal.load(pilot_path, decisions["parent"])
    if (
        decisions["stage"] != "decide"
        or decisions["version"] != audit["version"]
        or decisions["parent"] != audit["pilot_receipt"]
        or decisions["tasks"].keys() != audit["tasks"].keys()
    ):
        raise ValueError("Mismatched development files")
    for k, row in decisions["tasks"].items():
        if any(audit["tasks"][k][col] != v for col, v in row.items()):
            raise ValueError("Changed decisions")
    output = results(pilot, audit)
    output["wall"].insert(1, decisions["seconds"])
    output["receipts"] = [decisions["parent"], audit["parent"], expected]
    return output


def results(pilot, audit):
    if (pilot["stage"], audit["stage"]) != ("pilot", "assess") or pilot[
        "version"
    ] != audit["version"]:
        raise ValueError("Incompatible runs")
    tasks = pilot["tasks"]
    if tasks.keys() != audit["tasks"].keys() or not tasks:
        raise ValueError("Task set changed")
    panel = {}
    for name, p in tasks.items():
        e = p["evidence"]
        a = audit["tasks"][name]
        order = a["orders"]
        if (
            order["robust"] != [r["model"] for r in e["shortlist"]]
            or order["score"] != e["by_loss"]
            or order["pairs"] != [r["model"] for r in e["complementary"]]
        ):
            raise ValueError("Pilot order changed")
        base = a["outer"]["linear"]
        oracle = min(a["outer"].values())
        if not base > 0:
            raise ValueError("Relative regret undefined for a perfect control")

        def subset(pool):
            key = "+".join(x for x in order["fixed"] if x in pool)
            winner = a["locked"][key]
            valid = set(pool) | {"linear"}
            eligible = {
                k: v for k, v in a["validation"].items() if set(k.split("+")) <= valid
            }
            if winner not in eligible or eligible[winner] != min(eligible.values()):
                raise ValueError("Selection did not follow validation")
            loss = a["outer"][winner]
            best_inside = min(a["outer"][k] for k in eligible)
            cpu = sum(a["cpu"][k] for k in sorted(valid)) + sum(
                a["refit_cpu"][k] for k in winner.split("+")
            )
            return dict(
                method=winner,
                loss=loss,
                regret=(loss - oracle) / base,
                cpu=cpu,
                omitted=(best_inside - oracle) / base,
                selection=(loss - best_inside) / base,
            )

        cases = {}
        for size in (1, 2, 4, 6):
            slots = {k: subset(v[:size]) for k, v in order.items()}
            rows = [subset(s) for s in combinations(order["fixed"], size)]
            slots["random"] = {
                k: mean(r[k] for r in rows)
                for k in ("loss", "regret", "cpu", "omitted", "selection")
            }
            cases[str(size)] = slots
        solos = {k: a["outer"][k] for k in order["fixed"]}
        top = min(solos, key=solos.get)
        best = min(a["outer"], key=a["outer"].get)
        # Reconstruct the training-size sensitivity choice. Fit order breaks exact ties.
        keys = [
            n
            for n in ["linear", *order["fixed"]]
            if n in {"linear", *order["robust"][:2]}
        ]
        universe = ["+".join(f) for n in (1, 2) for f in combinations(keys, n)]
        earlier = {k: a["earlier"][k] for k in universe}
        recent = {k: a["validation"][k] for k in universe}
        stability = refit_choice.choose(earlier, recent)
        if (
            stability != a["stability"]
            or stability["recent"] != cases["2"]["robust"]["method"]
        ):
            raise ValueError("Finalist decision changed")
        panel[name] = dict(
            stability={
                k: dict(method=v, loss=a["outer"][v]) for k, v in stability.items()
            },
            history_cpu=sum(a["history_cpu"].values()),
            metric=e["metric"],
            split=e["split"],
            control=base,
            oracle=oracle,
            hindsight=best,
            slots=cases,
            solo_winner=top,
            top_pick={k: v[0] for k, v in order.items()},
            best_rank={k: v.index(top) + 1 for k, v in order.items()},
            best_pair_reachable={
                k: set(best.split("+")) <= set(v[:2]) | {"linear"}
                for k, v in order.items()
            },
            top_two_missed={
                k: [i for i in v[2:] if solos[i] < min(solos[j] for j in v[:2])]
                for k, v in order.items()
            },
            pilot_cpu=sum(p["times"].values()),
            planning_cpu=p["planning_cpu"],
        )
    datasets = list(panel.values())

    def match(a, b):
        outcomes = [compare(x, y) for x, y in zip(a, b, strict=True)]
        return {k: outcomes.count(k) for k in ("win", "tie", "loss")}

    size_results = {}
    for size in cases:

        def col(key, value):
            return [d["slots"][size][key][value] for d in datasets]

        size_results[size] = {
            k: dict(
                median_regret=median(col(k, "regret")),
                mean_regret=mean(col(k, "regret")),
                mean_omitted=mean(col(k, "omitted")),
                mean_selection=mean(col(k, "selection")),
                cpu=sum(col(k, "cpu")),
                robust_against=match(col("robust", "loss"), col(k, "loss")),
            )
            for k in ("fixed", "score", "pairs", "robust", "random")
        }

    def losses(size):
        return [v["slots"][str(size)]["robust"]["loss"] for v in datasets]

    def stability_report(k):
        left = [row["stability"][k]["loss"] for row in datasets]
        right = [row["stability"]["recent"]["loss"] for row in datasets]
        effects = [a / b - 1 for a, b in zip(left, right)]
        return dict(
            **match(left, right),
            median_change=median(effects),
            mean_change=mean(effects),
        )

    return dict(
        stability={k: stability_report(k) for k in ("earlier", "minimax", "average")},
        history_cpu=sum(t["history_cpu"] for t in datasets),
        tasks=panel,
        by_slots=size_results,
        standalone_first_hits={
            k: sum(d["best_rank"][k] == 1 for d in datasets) for k in order
        },
        reachable_at_two={
            k: sum(d["best_pair_reachable"][k] for d in datasets) for k in order
        },
        robust_change={
            f"{i}_vs_{j}": match(losses(i), losses(j))
            for i, j in [(2, 1), (4, 2), (6, 2)]
        },
        common_pilot_cpu=sum(d["pilot_cpu"] for d in datasets),
        planning_cpu=sum(d["planning_cpu"] for d in datasets),
        audit_cpu=sum(
            sum(v["cpu"].values()) + sum(v["refit_cpu"].values())
            for v in audit["tasks"].values()
        ),
        wall=[pilot["seconds"], audit["seconds"]],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot", type=Path)
    cli.add_argument("decisions", type=Path)
    cli.add_argument("assessment", type=Path)
    cli.add_argument("--expect", required=True)
    args = cli.parse_args()
    print(
        json.dumps(
            verified(args.pilot, args.decisions, args.assessment, args.expect),
            indent=2,
            allow_nan=False,
        )
    )
