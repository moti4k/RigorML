"""Evaluate a pinned allocation with held-out forecasts, using a separate process."""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from ml_system.auto import seal
from .choose import plan
from .freeze import panel, design
from ..effort.run import evaluate, value


def compare(rows, choices):
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
    summary, effects = {}, {}
    for mode, picked in choices["picks"].items():
        costs = sum(b["seconds"] for b in choices["bids"] if b["id"] in picked)
        if mode != "unlimited" and costs > choices["budget_ms"]:
            raise ValueError("Exceeded compute cap")
        gains = []
        for items in by_task.values():
            base = np.mean([r["card"] for r in items])
            used = np.mean(
                [r["quality"] if r["id"] in picked else r["card"] for r in items]
            )
            gains.append((base - used) / max(base, 1e-8))
        g = effects[mode] = np.array(gains)
        summary[mode] = dict(
            extra_ms=costs,
            repeats=len(picked),
            mean=float(g.mean()),
            wins=int((g > 1e-10).sum()),
            ties=int((abs(g) <= 1e-10).sum()),
            losses=int((g < -1e-10).sum()),
        )
    rng = np.random.default_rng(2903)
    samples = rng.integers(len(by_task), size=(10000, len(by_task)))
    bounds = {}
    challenger = "coverage" if "coverage" in effects else "history"
    for mode in ("fixed", "cheapest", "history"):
        if mode == challenger:
            continue
        diff = effects[challenger] - effects[mode]
        interval = np.quantile(diff[samples].mean(axis=1), [0.025, 0.975]).tolist()
        bounds[mode] = dict(mean=float(diff.mean()), interval=interval)
    brier = [r["brier"] for r in rows if r["brier"] is not None]
    constant = [(float(r["event"]) - 0.1) ** 2 for r in rows if r["event"] is not None]
    return dict(
        policies=summary,
        contrasts=bounds,
        gradable=len(brier),
        brier=float(np.mean(brier)) if brier else None,
        fixed_p10=float(np.mean(constant)) if constant else None,
        decision="replicate"
        if all(c["interval"][0] > 0 for c in bounds.values())
        else "hold",
    )


def grade(raw, root, expect):
    choices = seal.load(root / "choices.json", expect)
    lock = seal.load(root / "lock.json", choices["lock"])
    followup = choices["followup"]
    _, _, CASES = panel(followup)
    if choices != plan(root, choices["lock"], followup):
        raise ValueError("Different plan or implementation")
    rows = []
    for i, (name, seed) in enumerate(CASES):
        case = lock["cases"][i]
        _, d, card = design(raw, i, followup)
        if d.fingerprint != case["data"]:
            raise ValueError("Replaced data")
        bid = choices["bids"][i]
        row = dict(id=bid["id"], task=name, seed=seed, event=None, brier=None)
        for arm in ("card", "quality"):
            folder = root / str(i) / arm
            decision = seal.load(folder / "decision.json", case["arms"][arm]["receipt"])
            predictions = folder / "forecasts.npz"
            if (
                decision["over_budget"]
                or seal.sha(predictions) != decision["artifacts"]["forecasts.npz"]
            ):
                raise ValueError("Invalid run")
            with np.load(predictions, allow_pickle=False) as archive:
                error = evaluate(d, card["domain"], d.audit, archive["selected"])
            row[arm] = value(d, card["domain"], error)
            if arm == "quality":
                pair = decision["decision"]["effort"].get("paired")
                if pair and pair["half_width"] is not None:
                    row["event"] = (
                        pair["control"] - pair["candidate"]
                        > pair["half_width"] + 0.005 * pair["control"]
                    )
                    row["brier"] = (bid["utility"] - row["event"]) ** 2
        rows.append(row)
    result = compare(rows, choices)
    print(result)
    return dict(
        choices=expect, evaluation=seal.sha(__file__), results=result, rows=rows
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--expect", required=True)
    args = cli.parse_args()
    print(seal.save(args.root / "audit.json", grade(args.raw, args.root, args.expect)))
