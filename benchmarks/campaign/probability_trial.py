"""Run C80 on the previously prepared MLE-bench splits, with grading in a separate process."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

from ml_system import classify, workflow
from ml_system.campaign.mle_replay import verify
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.temporal_run import files_at, pin

HERE = Path(__file__).resolve().parent
CASES = {"leaf": "leaf-c39", "spooky": "spooky-research-c38"}
MODULE = "benchmarks.campaign.probability_trial"


def contracts(name):
    folder = HERE / "tasks"
    return read(folder / f"mle-{CASES[name]}.json"), read(folder / f"mle-{name}-c80.json")


def export(run, public, check):
    key, ids, classes, predictions = classify.predict_all(run, public / "test.csv")
    sample = pd.read_csv(public / "sample_submission.csv", dtype={key: str})
    if not ids.equals(sample[key]) or list(sample) != [key, *classes]:
        raise ValueError("Class or ID order differs from the benchmark template")
    folder = run / "forecasts"
    folder.mkdir(exist_ok=True)
    for seed, candidates in predictions.items():
        for arm, values in candidates.items():
            dest = folder / f"{seed}-{arm}.csv"
            data = classify.submission(key, ids, classes, values).to_csv(index=False).encode()
            if not check and not dest.exists():
                with dest.open("xb") as file:
                    file.write(data)
            if dest.read_bytes() != data:
                raise ValueError("Stored predictions differ from reload")


def worker(action, root, name, shared):
    _, spec = contracts(name)
    public = root / name / "public"
    run = root / ("shared" if shared else "independent") / name
    if action == "train":
        if not shared:
            spec = dict(spec, max_fits=4*len(spec["seeds"]))
        t = perf_counter()
        values = classify.fit(run, spec, public / "train.csv", shared=shared)
        print(name, run.parent.name, values["budget"], "elapsed", round(perf_counter()-t, 3), flush=True)
    else:
        export(run, public, action == "check")


def freeze(root):
    if sys.platform != "darwin":
        raise RuntimeError("The study driver uses the macOS sandbox. The standalone classifier is portable.")
    paths = [root / "grades.json", HERE / "reports", HERE.parents[1] / "experiments"]
    probes, test = [], []
    for name in CASES:
        case = root / name
        old, _ = contracts(name)
        verify(case / "public", old["prepared_md5"]["public"])
        paths.extend([case / "private", case / "raw", root / (name + ".source")])
        probes.extend([case / "private/test.csv", root / (name + ".source")])
        test.extend([case / "public/test.csv", case / "public/sample_submission.csv"])
    fit_prefix = workflow.sandbox_command([*paths, *test])
    predict_prefix = workflow.sandbox_command([*paths, *(root / k / "public/train.csv" for k in CASES)])
    workflow.command(["-c", workflow.ISOLATION_PROBE, *probes, *test], prefix=fit_prefix)
    workflow.command(["-c", workflow.ISOLATION_PROBE, *probes,
                      *(root / k / "public/train.csv" for k in CASES)], prefix=predict_prefix)
    frozen = {}
    for kind in ("shared", "independent"):
        for name in CASES:
            run = root / kind / name
            args = [root, "--name", name, "--kind", kind]
            workflow.command(["-m", MODULE, "train", *args], prefix=fit_prefix)
            for action in ("predict", "check"):
                workflow.command(["-m", MODULE, action, *args], prefix=predict_prefix)
            receipt = dict(selection=read(run / "selection.json"), fits=read(run / "freeze.json"),
                           forecasts=files_at(run / "forecasts"))
            frozen[f"{kind}/{name}"] = receipt
            if kind == "independent":
                for key in ("forecasts", "selection"):
                    if receipt[key] != frozen[f"shared/{name}"][key]:
                        raise ValueError("Reusing the full fit changed the result")
    pin(root / "frozen.json", dict(driver=sha(Path(__file__)), runs=frozen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "train", "predict", "check"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--name", choices=CASES)
    parser.add_argument("--kind", choices=("shared", "independent"))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.root.resolve())
    else:
        worker(args.action, args.root.resolve(), args.name, args.kind == "shared")
