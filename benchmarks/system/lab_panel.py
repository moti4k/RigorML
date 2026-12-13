"""Evaluate Lab in fresh processes. No holdout feedback enters the next proposal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from ml_system import lab
from ml_system.challenge import Run, seal
from ml_system.fit_budget import sha
from ml_system.lab_agents import digest
from ml_system.sealed import read

SEEDS = (42, 112, 1121)


def config(row, seed):
    task = {k: row[k] for k in ("metric", "target", "group", "time", "text")}
    task["split"] = "time" if task["time"] else "group" if task["group"] else "iid"
    task["name"] = "anonymous"
    return dict(task=task, brief=row["brief"], seed=seed, max_fits=16, folds=3, timeout=360)


def evaluate(args):
    opts, row, seed = args
    key = f'{row["name"]}-{seed}'
    root = opts.output / key
    before = time.monotonic()
    try:
        csv = opts.data / row["csv"]
        if row.get("csv_sha256") and sha(csv) != row["csv_sha256"]:
            raise ValueError("CSV snapshot changed")
        entry = None
        if opts.entries:
            entry = opts.entries / row["name"] / "entry.py"
            if digest(entry.read_text()) != read(entry.parent / "receipt.json")["source"]:
                raise ValueError("Entry changed")
        if not (root / "run.json").exists():
            lab.begin(root, csv, config(row, seed), family=row["family"], purpose=opts.purpose, control=entry,
                      branches=opts.branches, retrieval=not opts.no_retrieval, transfer=opts.transfer,
                      route=opts.route, image=bool(row.get("image_shape")))
        run = Run(root)
        meta = run.run["lab"]
        if (run.run["source_sha256"] != sha(csv) or run.cfg["seed"] != seed or meta["purpose"] != opts.purpose
                or meta["transfer"] != opts.transfer
                or meta["branches"] != opts.branches or meta["retrieval"] != (not opts.no_retrieval and opts.branches != "a")
                or meta["route"] != opts.route or run.attempt("control")["script"] != (sha(entry) if entry else None)):
            raise ValueError("Output directory belongs to another panel")
        report = lab.resume(root, opts.stage)
        if opts.stage == "development":
            print(key, "sealed", flush=True)
            return
        if lab.resume(root, "verify") != report:
            raise ValueError("Independent replay mismatch")
        context = read(root / "packets.json")
        slate = read(run.shortlist)
        decisions = read(run.decision)
        attempts = {n: run.result(n) for n in run.entries()}
        columns = ["recipe", "status", "script", "seconds", "fit_charge", "error", "oof", "model"]
        record = dict(key=key, seed=seed, metric=run.task.metric, family=row["family"],
                      source=run.run["source_sha256"], folds=run.run["folds"], rows=run.run["rows"],
                      purpose=meta["purpose"], traits=context["profile"]["traits"],
                      branches=meta["branches"], retrieval=meta["retrieval"], transfer=meta["transfer"],
                      route=context["packets"].get("b", {}).get("route", {}).get("specialist"), version=meta["version"],
                      implementation=digest(meta["snapshot"]), ledger=sha(run.shortlist),
                      decision=decisions["reason"], validation=slate["scores"], report=report,
                      proposals=read(root / "frozen.json")["proposals"],
                      attempts={n: {k: a.get(k) for k in columns} for n, a in attempts.items()},
                      runtime_seconds=round(time.monotonic()-before, 2))
        print(key, "verified", flush=True)
        return record
    except Exception as exc:
        print(key, type(exc).__name__, str(exc)[:280], flush=True)
        return dict(key=key, seed=seed, family=row["family"], failure=type(exc).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--entries", type=Path, help="Directory of manually reviewed standalone control entries")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--stage", choices=("development", "audit", "verify"), default="audit")
    parser.add_argument("--purpose", choices=("production", "contest"), default="contest")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--branches", choices=("both", "a", "b"), default="both")
    parser.add_argument("--no-retrieval", action="store_true")
    parser.add_argument("--route", choices=("static", "general", "auto"), default="static")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read(args.data / "manifest.json")
    jobs = [(args, r, seed) for seed in args.seeds for r in rows if not args.only or r["name"] in args.only]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(evaluate, jobs, chunksize=1))
    if args.stage != "development":
        path = args.output / ("partial.json" if args.only else "measured.json")
        if not path.exists():
            seal(path, results)
    if any(v and "failure" in v for v in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
