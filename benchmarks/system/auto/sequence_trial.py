"""Deterministic stress fixtures for a scheduler. These are not ML outcomes."""

import json
from ml_system.auto.sequence import Plan


def simulate(rule, first, turns=8):
    tasks = [dict(id=k, area=k, check="test") for k in "abcdefgh"]
    plan = Plan(tasks)
    paths = {k: ["passed"] for k in "abcdefgh"}
    paths["a"] = [first] * turns if first != "progress" else ["progress", "passed"]
    timeline = []
    for n in range(1, turns + 1):
        report = plan.report(lambda _: True)
        if rule == "active-first":
            available = [
                t["id"] for s in ("active", "open") for t in plan.tasks.values() if t["status"] == s
            ]
        elif rule == "rotation":
            available = [
                t["id"]
                for t in sorted(plan.tasks.values(), key=lambda r: r["last"])
                if t["status"] != "passed"
            ]
        else:
            available = report["next"]
        if not available:
            break
        k = available[0]
        outcome = paths[k].pop(0)
        plan.apply(
            dict(
                id=k,
                status="passed" if outcome == "passed" else "active",
                note="fixture",
                evidence=[dict(sha256=str(n) if first != "duplicate" or k != "a" else "same")],
                trial=dict(
                    version="1",
                    next_test="replicate",
                    minutes=1,
                    outcome="progress" if outcome == "duplicate" else outcome,
                ),
            ),
            n,
        )
        timeline.append(k)
    final = plan.report(lambda _: True)
    return dict(
        order="".join(timeline),
        areas=len(set(timeline)),
        passes=final["counts"].get("passed", 0),
        first_confirmation=plan.tasks["a"]["passed_at"],
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {
                scenario: {p: simulate(p, scenario) for p in ("active-first", "rotation", "adaptive")}
                for scenario in ("flat", "progress", "duplicate")
            },
            indent=2,
        )
    )
