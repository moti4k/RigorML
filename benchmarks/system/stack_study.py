"""C100 and C101. Freeze all stack predictions before grading any of them."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ml_system import diagnose, solve
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.stability import freeze

from . import decision_data, decision_validation, feature_confirmation

ROOT = Path(__file__).parent
SPEC = ROOT / "stack-c101.json"


def protect():
    sources = [Path(m.__file__) for m in (decision_data, decision_validation, feature_confirmation)]
    sources += [SPEC, Path(__file__), decision_data.SPEC, decision_validation.SPEC]
    for n in (95, 96):
        sources.extend(ROOT / f"decision-c{n}-{suffix}.json" for suffix in ("results", "votes"))
    return dict(solver=solve.sources(), study={p.name: sha(p) for p in sources})


def cases(root):
    jobs = feature_confirmation.inputs(root, SPEC, "c101")
    for item in jobs.values():
        item.update(votes=[], strategy="feature-stack")
    for study, loader in [("c95", decision_data), ("c96", decision_validation)]:
        spec = read(loader.SPEC)
        votes = read(ROOT / f"decision-{study}-votes.json")
        for case in spec["cases"]:
            name = case["name"]
            frame, task, candidates = loader.load(case, spec["sources"][case["source"]], root / "raw")
            source = root / (name + ".csv")
            content = frame.to_csv(index=False, lineterminator="\n").encode()
            if not source.exists():
                source.write_bytes(content)
            if source.read_bytes() != content:
                raise ValueError(f"CSV changed for {name}")
            for seed in spec["seeds"][:1 if task["split"] == "time" else 2]:
                key = f"{name}-{seed}" if study == "c95" else name
                if key in jobs:
                    raise ValueError("Repeated key")
                contract = dict(task=task, search=dict(seed=seed, max_fits=12, candidates=candidates),
                                protocol_sha256=sha(loader.SPEC))
                jobs[key] = dict(study=study, key=key, strategy="stack", contract=contract, csv=sha(source),
                                 family=case["family"], votes=[v["index"] for v in votes[key]])
    return jobs


def start(root, workers, hide):
    jobs = cases(root)
    freeze(root / "design.json", dict(sources=protect(), jobs=jobs))
    folders = {key: root / "runs" / key for key in jobs}
    tables = set(root.glob("*.csv"))
    for name, folder in folders.items():
        folder.mkdir(exist_ok=True, parents=True)
        freeze(folder / "case.json", jobs[name]["contract"])

    def lock(key):
        job = jobs[key]
        folder = folders[key]
        csv = root / (job["contract"]["task"]["name"] + ".csv")
        run = folder / "run"
        if (run / "result.json").exists():
            raise ValueError("Refusing to refreeze graded panels")
        masked = {*hide, root / "raw", *tables, *folders.values()} - {folder, csv}
        solve.run(folder / "case.json", csv, run, comparators=job["votes"], defer=True,
                  strategy=job["strategy"], hide=masked)
        print("verified", key, flush=True)
        return key, sha(run / "solve-lock.json")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        locks = dict(pool.map(lock, jobs))
    freeze(root / "frozen.json", dict(design=sha(root / "design.json"), locks=locks))


def finish(root):
    design = read(root / "design.json")
    lock = read(root / "frozen.json")
    jobs = design["jobs"]
    if (lock["design"] != sha(root / "design.json") or design["sources"] != protect()
            or lock["locks"] != {key: sha(root / "runs" / key / "run/solve-lock.json") for key in jobs}):
        raise ValueError("Frozen experiment changed")
    results = {}
    for key, job in jobs.items():
        run = root / "runs" / key / "run"
        report = solve.grade(run)
        seed = 101 if job["study"] == "c101" else 100
        checks = diagnose.inspect(run, draws=1000, seed=seed)
        receipt = read(run / "solution/receipt.json")
        budget = receipt["budget"]
        roles = ["original", "additional"] + (["features"] if seed == 101 else [])
        seconds = {role: sum(budget[role][stage]["seconds"] for stage in ("development", "refit"))
                   for role in roles}
        results[key] = dict(report=report, family=job["family"], study=job["study"], csv=job["csv"],
                            comparisons=checks["comparisons"], valid_draws=checks["valid"], fit_seconds=seconds,
                            outputs=receipt["outputs"], model=receipt["model"], choices=receipt["choices"])
    freeze(root / "results.json", dict(sources=design["sources"], design=lock["design"],
                                       freeze=sha(root / "frozen.json"), panels=results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "grade"])
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--hide", type=Path, action="append", default=[])
    args = cli.parse_args()
    base = args.root.resolve()
    if args.action == "freeze":
        start(base, args.workers, args.hide)
    else:
        finish(base)
