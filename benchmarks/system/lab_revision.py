"""Allow a separate implementation round after development feedback. Evaluate only on seed 42."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from benchmarks.system.lab_panel import config
from ml_system import challenge, lab_policy
from ml_system.fit_budget import sha
from ml_system.lab_agents import digest
from ml_system.sealed import read
from ml_system.task import score


def evaluate(job):
    row, args = job
    name = row["name"]
    root = args.output / name
    raw = args.initial / name / "entry.py"
    revision = args.revision / name / "entry.py"
    for p in (raw, revision):
        if digest(p.read_text()) != read(p.with_name("receipt.json"))["source"]:
            raise ValueError("Script changed")
    cfg = config(row, 42)
    cfg.update(max_fits=8)
    if not (root / "run.json").exists():
        challenge.start(root, args.data / row["csv"], cfg, raw, "Original Codex implementation")
    run = challenge.Run(root)
    with challenge.lock(root):
        if run.run["source_sha256"] != row["csv_sha256"] or run.attempt("control")["script"] != sha(raw):
            raise ValueError("Changed inputs")
        if "revision" not in run.entries():
            try:
                run.fit("revision", "independent", "Independent revision with three initial development scores",
                        script=revision)
            except Exception:
                if run.result("revision")["status"] != "failed":
                    raise
        if run.attempt("revision")["script"] != sha(revision):
            raise ValueError("Revision changed")
        _, _, _, scores = lab_policy.development(run)
        selected = min(scores, key=lambda n: ((-1 if run.task.higher else 1)*scores[n]["pooled"], n))
        if not run.shortlist.exists():
            challenge.seal(run.shortlist, dict(selected=selected, receipts=run.receipts()))
        if read(run.shortlist) != dict(selected=selected, receipts=run.receipts()):
            raise ValueError("Revised selection changed")
        if not run.report.exists():
            detail = run.compare(selected, "audit")
            challenge.seal(run.report, dict(**detail, selected=selected, shortlist=sha(run.shortlist)))
        report = read(run.report)
        challenge.verify(run.shortlist, report["shortlist"])
        path = challenge.verify(root / "audit.npz", report["predictions"])
        with np.load(path, allow_pickle=False) as data:
            y = run.task.target_values(run.data("audit"))
            for k, report_key in (("control", "control"), ("candidate", "selected_score")):
                if score(run.task, y, data[k], run.labels) != report[report_key]:
                    raise ValueError("Mismatched rescore")
        trial = run.result("revision")
        print(name, trial["status"], flush=True)
        return dict(**report, name=name, seed=42, folds=run.run["folds"], csv=row["csv_sha256"],
                    revision_seconds=trial["seconds"], status=trial["status"], error=trial.get("error"),
                    original=sha(raw), revision=sha(revision), development=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "initial", "revision", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    jobs = [(row, args) for row in read(args.data / "manifest.json") if not args.only or row["name"] in args.only]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(evaluate, jobs))
    if not args.only:
        challenge.seal(args.output / "measured.json", results)


if __name__ == "__main__":
    main()
