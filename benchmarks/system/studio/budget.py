"""Matched search caps. All 96 decisions are fixed before any audit is opened."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from .review import HERE

# The read-only viewer must not import a training runtime or need NumPy.
PANEL = tuple(dict.fromkeys(r["name"] for r in json.loads((HERE / "rounds.json").read_bytes())["results"]))

SEEDS = (181, 1181)
CAPS = (1, 4, 8)


def trial(root, download):
    from .rounds import prepare
    from ml_system.arena.workflow import freeze, audit
    from ml_system.studio.runtime import emit

    root.mkdir(exist_ok=True, parents=True)
    records = []
    for name in PANEL:
        df, contract = prepare(root / "raw", name, download)
        temporal = contract["split"] == "time"
        csv = root / (name + ".csv")
        df.to_csv(csv, mode="x", index=False)
        for seed in SEEDS[:1] if temporal else SEEDS:
            for cap in CAPS:
                cfg = dict(
                    goal="Measure the return on additional development trials",
                    unit="one row",
                    known_at="supplied predictors",
                    data_origin="public example",
                    failure_cost="prediction loss",
                    family=name,
                    domain="forecast" if temporal else "table",
                    purpose="contest",
                    period=4 if name == "UKgas" else 12,
                    seconds=180,
                    contract=dict(contract, target="target", seed=seed),
                    trials=cap,
                )
                folder = root / f"{name}-{seed}-{cap}"
                receipt = freeze(folder, csv, cfg)
                data = json.loads((folder / "decision.json").read_bytes())
                test = data["decision"]
                records.append(
                    dict(
                        name=name,
                        seed=seed,
                        cap=cap,
                        metric=contract["metric"],
                        choice=test["chosen"],
                        trials=len(test["trials"]),
                        check=test["check_score"],
                        seconds=data["elapsed_seconds"],
                        receipt=receipt,
                    )
                )
                emit(len(records), "seconds", data["elapsed_seconds"], stage="Search")
    lock = json.dumps(records, sort_keys=True).encode()
    (root / "sealed.json").write_bytes(lock)
    scored = []
    for r in records:
        name = r["name"]
        held = audit(root / f"{name}-{r['seed']}-{r['cap']}", root / (name + ".csv"), r["receipt"])
        scored.append(dict(**r, loss=held["scores"]["selected"]))
    return dict(records=scored, seal=sha256(lock).hexdigest())


def points(earlier, later):
    return 200 * (earlier - later) / (earlier + later) if earlier + later else 0.0


def report(raw):
    rows = raw["records"]
    expected = [
        (k, s, c)
        for k in PANEL
        for s in (SEEDS[:1] if k in {"AirPassengers", "nottem", "UKgas", "sunspot.month"} else SEEDS)
        for c in CAPS
    ]
    if [(r["name"], r["seed"], r["cap"]) for r in rows] != expected:
        raise ValueError("Unexpected panel")
    stripped = [{k: v for k, v in r.items() if k != "loss"} for r in rows]
    if sha256(json.dumps(stripped, sort_keys=True).encode()).hexdigest() != raw["seal"]:
        raise ValueError("Decision digest mismatch")
    out = []
    for cap in CAPS:
        tasks = {}
        for name in PANEL:
            a = [r for r in rows if r["name"] == name and r["cap"] == 1]
            b = [r for r in rows if r["name"] == name and r["cap"] == cap]
            tasks[name] = {
                key: mean(points(x[key], y[key]) for x, y in zip(a, b, strict=True))
                for key in ("check", "loss")
            }
        diffs = [v["loss"] for v in tasks.values()]
        arm = [r for r in rows if r["cap"] == cap]
        out.append(
            dict(
                cap=cap,
                tasks=tasks,
                wins=sum(x > 0.5 for x in diffs),
                ties=sum(abs(x) <= 0.5 for x in diffs),
                losses=sum(x < -0.5 for x in diffs),
                seconds=median(r["seconds"] for r in arm),
                tested=sum(r["trials"] for r in arm),
                seconds_total=sum(r["seconds"] for r in arm),
                mismatches=sum(v["check"] > 0.5 and v["loss"] < -0.5 for v in tasks.values()),
            )
        )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    raw = trial(args.folder, args.download)
    report(raw)
    print(json.dumps(raw, indent=2, allow_nan=False))
