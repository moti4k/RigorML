"""Audit hourly clock changes and independently toggle two partial-day mechanisms."""

import argparse
import json
from math import isclose
from pathlib import Path

from ml_system.auto import lag_audit, panel_evidence, seal
from . import study

HERE = Path(__file__).parent
DELAYS = (0, 1, 24, 96)
ARMS = ("control", "lead", "partial", "both")
MASK = ("origin", "rows", "missing", "leads", "start_utc")


def _compact(source, case):
    """Store one mask per case and one score vector per model and experiment."""
    original = study.saved(case)
    mask = versions = None
    parity = []
    data = {}

    def add(key, path, delay, arm=None):
        nonlocal mask, versions
        path = path / f"{case}.json"
        r = json.loads(path.read_bytes())
        if versions is None:
            versions = r["versions"]
        c = r["card"]
        lag = c.get("delay", 0)
        if (
            c["task"] != "series"
            or c["horizon"] != 24
            or c["stride"] != 24
            or c["folds"] != 64
            or lag != delay
            or c["refresh"]
            or c.get("lead_lags", False) != (arm in ("lead", "both"))
            or c.get("partial_fit", False) != (arm in ("partial", "both"))
            or original["data_sha256"] != r["data_sha256"]
            or versions != r["versions"]
            or original["metric"] != r["metric"]
            or not r["scope"].startswith("Development diagnostics only.")
        ):
            raise ValueError(f"Different study design for {key}")
        marks = [{k: row[k] for k in MASK} for row in r["folds"]]
        if mask is None:
            mask = marks
        if mask != marks:
            raise ValueError("Mismatched grid")
        methods = list(study.PANELS[case])
        if not arm:
            methods.extend(
                f"blend_{rule}_lag{lag}"
                for lag in (c["blend_delays"] or [])
                for rule in ("pooled", "pooled_clip")
            )
        panel_evidence.development(r, methods)
        for old, row in zip(original["folds"], r["folds"], strict=True):
            if (
                any(row[k] != old[k] for k in ("origin", "rows", "missing"))
                or row["available_before"] != row["origin"] - delay
            ):
                raise ValueError("Different availability or evaluation rows")
            if key == "matched":
                parity.extend(
                    abs(old["scores"][k] - row["scores"][k])
                    for k in old["scores"]
                    if k in row["scores"]
                )
            if delay == 0 and not all(
                isclose(
                    old["scores"][k], row["scores"][k], abs_tol=1e-10, rel_tol=1e-10
                )
                for k in methods
                if k in old["scores"]
            ):
                raise ValueError("Failed zero-delay parity")
        data[key] = dict(
            card=c,
            code_sha256=r["code_sha256"],
            report_sha256=seal.sha(path),
            pooled={k: r["pooled"][k] for k in methods},
            scores={k: [row["scores"][k] for row in r["folds"]] for k in methods},
        )

    add("matched", source / "matched", 0)
    for lag in DELAYS:
        add(str(lag), source / "reports" / str(lag), lag)
    for lag in (1, 12):
        for arm in ARMS:
            add(f"{lag}-{arm}", source / "arms" / str(lag) / arm, lag, arm)
    return dict(
        mask=mask,
        studies=data,
        versions=versions,
        earlier_parity=dict(
            versions=original["versions"],
            comparisons=len(parity),
            max_error=max(parity),
        ),
        **{k: original[k] for k in ("scope", "data_sha256", "metric")},
    )


def unpack(pack, key):
    item = pack["studies"][key]
    lag = item["card"]["delay"]
    if any(len(values) != len(pack["mask"]) for values in item["scores"].values()):
        raise ValueError("Incomplete block scores")
    rows = [
        dict(
            row,
            available_before=row["origin"] - lag,
            scores={k: values[i] for k, values in item["scores"].items()},
        )
        for i, row in enumerate(pack["mask"])
    ]
    return dict(
        folds=rows,
        **{k: item[k] for k in ("card", "pooled", "code_sha256")},
        **{k: pack[k] for k in ("scope", "versions", "data_sha256", "metric")},
    )


def partial(pack, lag):
    reports = {key: unpack(pack, f"{lag}-{key}") for key in ARMS}
    base = reports["control"]
    cols = ("ridge", "hist", "linear_mean")
    result = {}
    for key, r in reports.items():
        lhs, rhs = [dict(x["card"]) for x in (base, r)]
        lead = rhs.pop("lead_lags", False)
        part = rhs.pop("partial_fit", False)
        if (
            lhs != rhs
            or r["code_sha256"] != base["code_sha256"]
            or lhs["delay"] != lag
            or lead != (key in ("lead", "both"))
            or part != (key in ("partial", "both"))
        ):
            raise ValueError("Only the two specified clock changes may differ")
        panel_evidence.development(r, cols)
        result[key] = {
            k: lag_audit._difference(
                base["folds"][8:], r["folds"][8:], [k] * 56, [k] * 56, 7
            )
            for k in cols
        }
    if lag == 1:
        previous = unpack(pack, "1")
        for a, b in zip(base["folds"], previous["folds"], strict=True):
            if any(a["scores"][k] != b["scores"][k] for k in cols):
                raise ValueError("Failed one-hour control parity")
    values = {k: v["linear_mean"]["refit"] for k, v in result.items()}
    return dict(
        arms=result,
        interaction=values["both"]
        - values["partial"]
        - values["lead"]
        + values["control"],
    )


def evaluate(case, pack):
    scores = {
        str(lag): lag_audit.compare(
            unpack(pack, "matched"),
            unpack(pack, str(lag)),
            study.PANELS[case],
            8,
            7,
            projection=True,
        )
        for lag in DELAYS
    }
    if any(
        v["change"] or v.get("changed_choices")
        for v in scores["0"]["policies"].values()
    ):
        raise ValueError("Zero delay should not change predictions")
    return dict(delay=scores, partial={str(lag): partial(pack, lag) for lag in (1, 12)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.output) != bool(args.reports):
        parser.error("Use --reports and --output together")
    folder = args.output or HERE / "clocks"
    if args.output:
        folder.mkdir()
    results = {}
    for case in study.SERIES:
        path = folder / f"{case}.json"
        if args.reports:
            pack = _compact(args.reports, case)
            pack["analysis"] = evaluate(case, pack)["partial"]
            with path.open("x") as f:
                json.dump(pack, f, allow_nan=False, separators=(",", ":"))
                f.write("\n")
        pack = json.loads(path.read_bytes())
        results[case] = evaluate(case, pack)
        if results[case]["partial"] != pack["analysis"]:
            raise ValueError(f"Changed mechanism summary for {case}")
    deltas = [
        [
            r["partial"][d]["arms"]["lead"]["linear_mean"]["relative_percent"]
            for r in results.values()
        ]
        for d in ("1", "12")
    ]
    results["consider_lead_followup"] = all(
        sum(x < 0 for x in changes) >= 2 and max(changes) <= 1 for changes in deltas
    )
    print(json.dumps(results, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
