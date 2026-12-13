"""Register and seal independent local MLE-bench replays before grading."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean, stdev
import subprocess
import sys
import time
from uuid import uuid4

REVISION = "3f3a50b15ed3a7362562dd3153bae373dde8f4d5"
INVENTORY = Path(__file__).resolve().parents[1] / "campaign/reports/mle-suite-inventory-c38.json"
SUPPORTED = ("leaf-classification", "spooky-author-identification", "random-acts-of-pizza",
             "denoising-dirty-documents")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _sha(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def _seeds(seeds):
    if len(seeds) < 3 or len(set(seeds)) != len(seeds) or not all(type(s) is int and s >= 0 for s in seeds):
        raise ValueError("Provide at least three distinct nonnegative seeds")


def register(panel, task, seeds, release, budget):
    """Issue distinct run IDs for one known, previously exposed competition."""
    if task not in SUPPORTED:
        raise ValueError("Unsupported local replay")
    _seeds(seeds)
    if not release.strip() or not budget.strip():
        raise ValueError("Register a common release and resource budget")
    spec = dict(revision=REVISION, task=task, seeds=seeds, release=release, budget=budget,
                scope="retrospective", created_ns=time.time_ns(), embargo="all_runs_frozen_before_grading")
    panel.mkdir(parents=True, exist_ok=False)
    _write(panel / "registration.json", spec)
    contract = _sha(panel / "registration.json")
    for seed in seeds:
        run = panel / "runs" / str(seed)
        run.mkdir(parents=True)
        _write(run / "job.json", dict(seed=seed, run_id=uuid4().hex, contract_sha256=contract))
    return dict(**spec, contract_sha256=contract)


def _manifest(panel):
    path = panel / "registration.json"
    spec, contract = _read(path), _sha(path)
    _seeds(spec["seeds"])
    if spec["revision"] != REVISION or spec["task"] not in SUPPORTED or spec["scope"] != "retrospective":
        raise ValueError("Invalid benchmark registration")
    runs, identifiers, files = [], set(), set()
    for seed in spec["seeds"]:
        run = panel / "runs" / str(seed)
        job = _read(run / "job.json")
        key = job["run_id"]
        if (job["contract_sha256"] != contract or job["seed"] != seed or key in identifiers
                or not re.fullmatch("[0-9a-f]{32}", key)):
            raise ValueError("Run IDs, seeds and contract must match registration")
        identifiers.add(key)
        csv, failure = run / "submission.csv", run / "failure.json"
        if csv.exists() and failure.exists():
            raise ValueError("A run cannot both succeed and fail")
        result = csv if csv.exists() else failure
        if not result.is_file():
            raise ValueError("Incomplete panel. Unreported results are unknown, not failed trials")
        info = result.stat()
        identity = info.st_dev, info.st_ino
        if result.is_symlink() or identity in files or info.st_mtime_ns < spec["created_ns"]:
            raise ValueError("Require separate files produced after registration")
        files.add(identity)
        status = "submitted" if result == csv else _read(failure).get("reason")
        if result == failure and status not in ("timeout", "no_submission", "run_error"):
            raise ValueError("Unknown terminal run status")
        runs.append(dict(seed=seed, run_id=key, status=status, sha256=_sha(result)))
    return dict(contract_sha256=contract, registration=spec, runs=runs)


def freeze(panel):
    """Seal every export or recorded failure without opening an answer or loading a grader."""
    manifest = _manifest(panel)
    path = panel / "frozen.json"
    _write(path, manifest)
    return dict(frozen_sha256=_sha(path), seeds=manifest["registration"]["seeds"],
                distinct_exports=len({r["sha256"] for r in manifest["runs"] if r["status"] == "submitted"}))


def _sealed(panel):
    path = panel / "frozen.json"
    if not path.is_file() or _read(path) != _manifest(panel):
        raise ValueError("Freeze the complete panel before grading and leave all exports unchanged")
    return _read(path)


def summarize(tasks, seeds, records):
    """Compute Any Medal per seed on the declared denominator, then mean and SEM.

    Records contain task, seed, a distinct run_id, and a boolean any_medal. An
    absent record or null result is unknown. A documented terminal failure has
    any_medal=false. No score is reported for an incomplete panel.
    """
    _seeds(seeds)
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Declare each task exactly once")
    outcomes, identifiers = {}, set()
    for row in records:
        task, seed, identifier = row["task"], row["seed"], row["run_id"]
        if (task not in tasks or type(seed) is not int or seed not in seeds or (task, seed) in outcomes
                or not identifier or identifier in identifiers):
            raise ValueError("Unexpected or duplicate run")
        identifiers.add(identifier)
        medal = row.get("any_medal")
        if medal is not None and type(medal) is not bool:
            raise ValueError("Expected a boolean medal status or null")
        outcomes[task, seed] = medal
    unknown = [dict(task=t, seed=s) for t in tasks for s in seeds if outcomes.get((t, s)) is None]
    rates = {}
    if not unknown:
        rates = {str(s): 100. * sum(outcomes[t, s] for t in tasks) / len(tasks) for s in seeds}
    return dict(tasks=len(tasks), seeds=len(seeds), expected_runs=len(tasks) * len(seeds),
                unknown=unknown, per_seed_percent=rates,
                any_medal_percent=fmean(rates.values()) if rates else None,
                sem_percentage_points=stdev(rates.values()) / math.sqrt(len(seeds)) if rates else None)


def check(task, reference, prepared, board):
    """Verify public preparation hashes, pinned source and Git LFS board. No private reads."""
    import yaml

    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(reference), *args])

    if (task not in SUPPORTED or git("rev-parse", "HEAD").decode().strip() != REVISION
            or git("status", "--porcelain", "--", "mlebench", "experiments/splits")):
        raise ValueError("Require a clean pinned MLE-bench checkout")
    inventory = _read(INVENTORY)
    split = reference / "experiments/splits/low.txt"
    if (inventory["mlebench_commit"] != REVISION or _sha(split) != inventory["split_sha256"]["low"]
            or task not in split.read_text().splitlines()):
        raise ValueError("Competition is outside the pinned Lite split")
    root = reference / "mlebench/competitions" / task
    pointer = git("show", f"HEAD:mlebench/competitions/{task}/leaderboard.csv")
    match = re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize (\d+)\n?", pointer)
    if not match or board.stat().st_size != int(match[2]) or _sha(board) != match[1].decode():
        raise ValueError("Supply the official board matching the pinned Git LFS object")
    checksums = yaml.safe_load((root / "checksums.yaml").read_text())
    public = {key: _sha(prepared / "public" / key, "md5") for key in checksums["public"]}
    if not public or public != checksums["public"]:
        raise ValueError("Public files differ from upstream checksum manifest")
    return dict(task=task, revision=REVISION, public_md5=public, board_sha256=_sha(board),
                grader_sha256=_sha(root / "grade.py"), helpers_sha256=_sha(reference / "mlebench/grade_helpers.py"),
                scope="Only files listed in the public checksum manifest were verified")


def _evaluate(panel, manifest, reference, prepared, board):
    """Called only after all seeds have been sealed and all public checks have passed."""
    import yaml

    task = manifest["registration"]["task"]
    root = reference / "mlebench/competitions" / task
    settings = yaml.safe_load((root / "config.yaml").read_text())
    checksums = yaml.safe_load((root / "checksums.yaml").read_text())
    answers = prepared / "private" / Path(settings["dataset"]["answers"]).name
    if _sha(answers, "md5") != checksums["private"][answers.name]:
        raise ValueError("Private file differs from upstream checksum manifest")
    sys.path.insert(0, str(reference.resolve()))
    try:
        from mlebench.grade_helpers import Grader, InvalidSubmissionError
        from mlebench.utils import read_csv
        grader = Grader.from_dict(settings["grader"])
    finally:
        sys.path.pop(0)
    for module in (Grader.__module__, grader.grade_fn.__module__, read_csv.__module__):
        if not Path(sys.modules[module].__file__).resolve().is_relative_to(reference.resolve()):
            raise ValueError("Grader imported from outside the pinned checkout")
    truth, leaderboard = read_csv(answers), read_csv(board)
    lower = grader.is_lower_better(leaderboard)
    records = []
    for run in manifest["runs"]:
        entry = dict(**run, task=task, score=None, any_medal=False, tier=None)
        if run["status"] == "submitted":
            submission = panel / "runs" / str(run["seed"]) / "submission.csv"
            try:
                # The upstream wrapper catches all exceptions. Preserve the same
                # rounding but keep unexpected grader errors out of the denominator.
                value = round(grader.grade_fn(read_csv(submission), truth), 5)
            except InvalidSubmissionError:
                entry["status"] = "invalid_submission"
            else:
                if not math.isfinite(value):
                    raise ValueError("Grader returned a nonfinite value")
                ranks = grader.rank_score(value, leaderboard)
                tier = next((k for k in ("gold", "silver", "bronze") if ranks[k + "_medal"]), None)
                entry.update(status="graded", score=float(value), any_medal=tier is not None, tier=tier)
        records.append(entry)
    return dict(metric=grader.name, lower_is_better=lower, records=records)


def grade(panel, reference, prepared, board):
    manifest = _sealed(panel)
    spec = manifest["registration"]
    path = panel / "grade.json"
    if path.exists():
        raise FileExistsError(path)
    audit = check(spec["task"], reference, prepared, board)
    result = _evaluate(panel, manifest, reference, prepared, board)
    if _sealed(panel) != manifest:
        raise ValueError("Panel changed during evaluation")
    summary = summarize([spec["task"]], spec["seeds"], result["records"])
    report = dict(registration=spec, audit=audit, frozen_sha256=_sha(panel / "frozen.json"),
                  scope="One previously exposed task. No Lite or full-suite estimate.",
                  **result, summary=summary)
    _write(path, report)
    return report


def leaf_receipt(panel, entries, public):
    """Reconcile the Leaf model's public fit receipts with the separate grader export."""
    manifest = _sealed(panel)
    spec = manifest["registration"]
    report = _read(panel / "grade.json")
    if (spec["task"] != "leaf-classification" or report["registration"] != spec
            or report["frozen_sha256"] != _sha(panel / "frozen.json")):
        raise ValueError("Grading and registration differ")
    summary = summarize([spec["task"]], spec["seeds"], report["records"])
    if summary["unknown"] or summary != report["summary"]:
        raise ValueError("Grade summary does not match the seed panel")
    inputs = {k: _sha(public / k) for k in ("train.csv", "test.csv", "sample_submission.csv")}
    source = Path(__file__).resolve()
    model = _sha(source.parents[2] / "ml_system/fewshot.py")
    rows = []
    for run, row in zip(manifest["runs"], report["records"], strict=True):
        output = entries / str(run["seed"])
        entry = _read(output / "entry.json")
        if (row["status"] != "graded" or row["run_id"] != run["run_id"]
                or not row["seed"] == run["seed"] == entry["seed"]
                or not row["sha256"] == run["sha256"] == entry["submission"] == _sha(output / "submission.csv")
                or entry["inputs"] != inputs or entry["model"] != model
                or row["any_medal"] != (row["tier"] is not None)):
            raise ValueError("Leaf receipt and frozen export differ")
        rows.append(dict(seed=row["seed"], score=row["score"], tier=row["tier"], any_medal=row["any_medal"],
                         submission_sha256=row["sha256"], entry_sha256=_sha(output / "entry.json")))
    return dict(scope=report["scope"], registration=spec, audit=report["audit"],
                model_sha256=model, adapter_sha256=_sha(source.with_name("lab_leaf.py")),
                inputs_sha256=inputs, frozen_sha256=report["frozen_sha256"], grade_sha256=_sha(panel / "grade.json"),
                metric=report["metric"], lower_is_better=report["lower_is_better"], runs=rows, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("register")
    start.add_argument("panel", type=Path)
    start.add_argument("--task", required=True, choices=SUPPORTED)
    start.add_argument("--seeds", required=True, nargs="+", type=int)
    start.add_argument("--release", required=True)
    start.add_argument("--budget", required=True)
    commands.add_parser("freeze").add_argument("panel", type=Path)
    receipt = commands.add_parser("leaf-receipt")
    receipt.add_argument("panel", type=Path)
    receipt.add_argument("--entries", type=Path, required=True)
    receipt.add_argument("--public", type=Path, required=True)
    for name in ("check", "grade"):
        command = commands.add_parser(name)
        if name == "grade":
            command.add_argument("panel", type=Path)
        else:
            command.add_argument("--task", required=True, choices=SUPPORTED)
        for label in ("reference", "prepared", "board"):
            command.add_argument("--" + label, type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    actions = {"register": register, "freeze": freeze, "check": check, "grade": grade, "leaf-receipt": leaf_receipt}
    result = actions[command](**args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
