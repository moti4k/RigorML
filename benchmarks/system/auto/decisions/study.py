"""Recompute the development comparison offline or rebuild from boost-study reports."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean

from ml_system.auto import feedback, panel_evidence

ROOT = Path(__file__).parent
PANELS = {
    "long275": ["hist", "hist_season", "linear_mean", "ridge"],
    "long374": ["hist", "linear_mean", "hist_season", "ridge"],
    "long560": ["ridge", "linear_mean", "hist", "hist_season"],
    "frequent": ["native_mean", "catboost", "lightgbm", "hist"],
}
RULES = ("pooled", "pooled_clip", "equal", "equal_clip")
SERIES = list(PANELS)[:3]


def compact(source, name):
    """Only public block statistics. No customer data or per-row predictions."""
    r = json.loads((source / f"{name}.json").read_bytes())
    columns = PANELS[name].copy()
    if name in SERIES:
        columns += ["past_blend"] + [
            f"blend_{key}_lag{lag}" for lag in (0, 4) for key in RULES
        ]
    panel_evidence.development(r, columns)
    rows = [
        {
            k: row[k]
            for k in ("origin", "available_before", "train", "rows", "missing")
            if k in row
        }
        | {"scores": {k: row["scores"][k] for k in columns}}
        for row in r["folds"]
    ]
    return dict(
        scope=r["scope"],
        metric=r["metric"],
        card=r["card"],
        data_sha256=r["data_sha256"],
        versions=r["versions"],
        folds=rows,
        pooled={k: r["pooled"][k] for k in columns},
    )


def evaluate(name, report):
    panel = PANELS[name]
    rows = report["folds"]
    panel_evidence.development(report, list(report["pooled"]))
    path = feedback.replay(report, panel, 8, [0, 1, 4])
    result = dict(
        task=name,
        input_sha256=report["data_sha256"],
        selection={str(r["extra_lag"]): r for r in path.pop("scenarios")},
        evaluation=path,
    )
    if name in SERIES:
        if len(rows) != 64 or any(
            not isclose(
                row["scores"]["blend_pooled_lag0"],
                row["scores"]["past_blend"],
                rel_tol=1e-10,
                abs_tol=1e-10,
            )
            for row in rows
        ):
            raise ValueError("Check horizon or original blend parity")
        result["blend"] = {}
        for lag in (0, 4):
            scores = {"half": "linear_mean"} | {
                key: f"blend_{key}_lag{lag}" for key in RULES
            }
            matched = panel_evidence.summarize("rmse", scores.values(), rows[8:])
            result["blend"][str(lag)] = {
                k: matched["pooled"][v] for k, v in scores.items()
            }
    return result


def choose(history):
    """Pick only from supplied training tasks, with one vote per task."""
    return min(
        ("half", *RULES), key=lambda k: mean(row[k] / row["half"] for row in history)
    )


def transfer(results, lag, group):
    output = {}
    for task in SERIES:
        excluded = {"long275", "long560"} if group and task != "long374" else {task}
        eligible = [name for name in SERIES if name not in excluded]
        pick = choose([results[name]["blend"][str(lag)] for name in eligible])
        held = results[task]["blend"][str(lag)]
        output[task] = dict(
            fit=eligible,
            pick=pick,
            change_percent=100 * (held[pick] / held["half"] - 1),
        )
    return output


def decision(results):
    gains = {}
    for name in SERIES:
        values = results[name]["blend"]["0"]
        gains[name] = 100 * (
            1 - values["equal_clip"] / min(values["half"], values["pooled"])
        )
    return dict(
        gain_vs_better_control_percent=gains,
        follow_up=sum(v > 0 for v in gains.values()) >= 2 and min(gains.values()) > -1,
        transfer={
            f"{kind}_{d}": transfer(results, d, kind == "family")
            for kind in ("task", "family")
            for d in (0, 4)
        },
    )


def saved(name):
    return json.loads((ROOT / f"{name}.json").read_bytes())


def check():
    results = {}
    for name in PANELS:
        report = saved(name)
        derived = evaluate(name, report)
        if derived != report["analysis"]:
            raise ValueError(f"Changed summary for {name}")
        results[name] = derived
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, help="Four local development reports")
    parser.add_argument("--output", type=Path, help="New directory for a local rebuild")
    args = parser.parse_args()
    if args.reports or args.output:
        if not (args.reports and args.output):
            parser.error("Provide both paths")
        args.output.mkdir()
        results = {}
        for name in PANELS:
            report = compact(args.reports, name)
            results[name] = report["analysis"] = evaluate(name, report)
            (args.output / f"{name}.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
    else:
        results = check()
    print(json.dumps(decision(results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
