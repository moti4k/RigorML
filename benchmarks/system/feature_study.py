"""C98. Re-run the first split of the numeric C95/C96 cases with matched feature tests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ml_system import diagnose, solve
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.stability import freeze

from . import decision_data, decision_validation

ROOT = Path(__file__).parent
SKIP = {"efficiency", "car", "tictactoe"}


def replay_inputs(root):
    root.mkdir(exist_ok=True, parents=True)
    jobs = {}
    for study, loader in [("c95", decision_data), ("c96", decision_validation)]:
        spec = read(loader.SPEC)
        raw = root / "raw"
        raw.mkdir(exist_ok=True)
        for case in spec["cases"]:
            if case["name"] in SKIP or case["family"] == "text":
                continue
            frame, task, _ = loader.load(case, spec["sources"][case["source"]], raw)
            name = case["name"]
            source = root / f"{name}.csv"
            data = frame.to_csv(index=False, lineterminator="\n").encode()
            if not source.exists():
                source.write_bytes(data)
            if source.read_bytes() != data:
                raise ValueError(f"Dataset changed for {name}")
            seed = spec["seeds"][0]
            key = f"{name}-{seed}" if study == "c95" else name
            contract = dict(task=task, search=dict(seed=seed, max_fits=24))
            jobs[name] = dict(contract=contract, csv=sha(source), family=case["family"], study=study, key=key)
    return jobs


def freeze_all(root, jobs, workers, hide):
    design = dict(jobs=jobs, sources=solve.sources(), trial=sha(Path(__file__)))
    freeze(root / "design.json", design)
    directories = {name: root / "runs" / name for name in jobs}
    tables = set(root.glob("*.csv"))
    for name, folder in directories.items():
        folder.mkdir(exist_ok=True, parents=True)
        freeze(folder / "case.json", jobs[name]["contract"])

    def fit(name):
        folder = directories[name]
        csv = root / f"{name}.csv"
        masked = {*hide, root / "raw", *tables, *directories.values()} - {folder, csv}
        run = folder / "run"
        if (run / "result.json").exists() and not (root / "frozen.json").exists():
            raise ValueError("Premature grade")
        solve.run(folder / "case.json", csv, run, hide=masked, strategy="features", defer=True)
        print("verified", name, flush=True)
        return name, sha(run / "solve-lock.json")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        locks = dict(pool.map(fit, jobs))
    freeze(root / "frozen.json", dict(design=sha(root / "design.json"), locks=locks))


def grade_all(root):
    design = read(root / "design.json")
    lock = read(root / "frozen.json")
    jobs = design["jobs"]
    if (lock["design"] != sha(root / "design.json") or design["sources"] != solve.sources()
            or design["trial"] != sha(Path(__file__))
            or lock["locks"] != {n: sha(root / "runs" / n / "run/solve-lock.json") for n in jobs}):
        raise ValueError("Post-freeze change")
    results = {}
    for name, job in jobs.items():
        run = root / "runs" / name / "run"
        report = solve.grade(run)
        checks = diagnose.inspect(run, draws=1000, seed=98)
        receipt = read(run / "solution/receipt.json")
        budget = receipt["budget"]
        if report["fits"] != 24 or budget["features"]["attempts"] != 12:
            raise ValueError("Unexpected fit budget")
        seconds = {role: sum(budget[role][stage]["seconds"] for stage in ("development", "refit"))
                   for role in ("original", "additional", "features")}
        results[name] = dict(report=report, source=job, comparisons=checks["comparisons"],
                             valid_draws=checks["valid"], attempts=budget["attempts"], fit_seconds=seconds,
                             forecast_sha256=receipt["outputs"], model_sha256=receipt["model"],
                             input_sha256=sha(run / "public/registration.json"))
    return dict(design=lock["design"], freeze=sha(root / "frozen.json"), sources=design["sources"],
                panels=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "grade"])
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--hide", type=Path, action="append", default=[])
    args = cli.parse_args()
    base = args.root.resolve()
    if args.action == "freeze":
        freeze_all(base, replay_inputs(base), args.workers, args.hide)
    else:
        freeze(base / "results.json", grade_all(base))
