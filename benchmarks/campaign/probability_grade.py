"""Audit both C80 task exports and both execution schedules before reading held labels."""
import argparse
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.campaign import probability_trial as trial
from benchmarks.campaign.mle_spooky_trial import verified_board
from benchmarks.release.compare import placement
from ml_system import classify, probability
from ml_system.campaign.mle_replay import official, verify
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.temporal_run import files_at, pin

REPORT = trial.HERE / "reports/mle-probability-c80.json"
REFERENCE = trial.HERE / "reports/mle-progress-c74.json"


def audit(root):
    frozen = read(root / "frozen.json")
    if sha(Path(trial.__file__)) != frozen["driver"]:
        raise ValueError("Changed trial driver")
    for name in trial.CASES:
        case = root / name
        old, spec = trial.contracts(name)
        prepared = read(case / "prepared.json")
        if verify(case / "public", old["prepared_md5"]["public"]) != prepared["files"]["public"]:
            raise ValueError("Inputs changed")
        for kind in ("shared", "independent"):
            run = root / kind / name
            plan, selections, receipt = classify.load(run)
            expected = spec if kind == "shared" else dict(spec, max_fits=12)
            forecasts = files_at(run / "forecasts")
            if (plan["spec"] != expected or plan["shared"] != (kind == "shared")
                    or plan["training_sha256"] != prepared["files"]["public"]["train.csv"]
                    or set(selections) != {str(s) for s in spec["seeds"]}
                    or receipt["budget"]["attempts"] != expected["max_fits"]
                    or receipt["budget"]["development"]["ok"] != 6
                    or receipt["budget"]["refit"]["ok"] != expected["max_fits"]-6
                    or frozen["runs"][f"{kind}/{name}"] != dict(selection=selections, fits=receipt,
                                                               forecasts=forecasts)):
                raise ValueError("Changed registration, selection, budget or forecast")
            for seed, item in selections.items():
                choice = min(probability.ARMS, key=item["selection_loss"].get)
                if item["selection_loss"]["linear"] - item["selection_loss"][choice] <= .001:
                    choice = "linear"
                if (item["selected"] != choice
                        or forecasts[seed+"-selected.csv"] != forecasts[f"{seed}-{choice}.csv"]):
                    raise ValueError("Export does not match the development winner")
        left, right = (frozen["runs"][f"{k}/{name}"] for k in ("shared", "independent"))
        if any(left[k] != right[k] for k in ("selection", "forecasts")):
            raise ValueError("Cache equivalence failed")
    return frozen


def paired(gains):
    """Average dependent seed differences per row before resampling."""
    values = np.mean(np.asarray(gains, dtype=float), axis=0)
    rng = np.random.default_rng(80)
    means = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    return dict(mean=float(values.mean()), interval95=np.quantile(means, [.025, .975]).tolist())


def evaluate(root, reference, boards, name, frozen):
    old, spec = trial.contracts(name)
    task = old["task"]
    history = next(row for row in read(REFERENCE)["measured"] if row["task"] == task)
    module = official(reference, old, "grade")
    from mlebench.grade_helpers import Grader
    from mlebench.utils import load_answers, read_csv

    board = verified_board(reference, old, boards / (task + ".csv"))
    if history["board"] != sha(board) or history["grader"] != sha(Path(module.__file__)):
        raise ValueError("The grading reference has changed")
    table = pd.read_csv(board)
    scores = [Decimal(str(x)) for x in table["score"]]
    grader = Grader(history["metric"], f"mlebench.competitions.{task}.grade:grade")
    private = root / name / "private"
    files = read(root / name / "prepared.json")["files"]
    if verify(private, old["prepared_md5"]["private"]) != files["private"]:
        raise ValueError("Labels changed")
    truth = load_answers(private / "test.csv")
    y = truth.drop(columns="id").to_numpy().argmax(axis=1)
    left = frozen["runs"]["shared/"+name]
    results = {}
    deltas = {key: [] for key in ("selected", "scaled-linear", "partner", "scaled-partner", "blend")}
    for prior in history["seeds"]:
        seed = str(prior["seed"])
        row, errors = {}, {}
        for arm in (*probability.ARMS, "selected"):
            file = root / "shared" / name / "forecasts" / f"{seed}-{arm}.csv"
            if sha(file) != left["forecasts"][file.name]:
                raise ValueError("Prediction changed")
            frame = read_csv(file)
            if list(frame) != list(truth) or not frame["id"].equals(truth["id"]):
                raise ValueError("Held identity or order changed")
            loss = grader(frame, truth)
            probs = frame.drop(columns="id").to_numpy()
            errors[arm] = probability.row_loss(probs, y)
            if loss is None or round(float(errors[arm].mean()), 5) != loss:
                raise ValueError("Grader and per-row computation disagree")
            thresholds = grader.rank_score(loss, table)
            tier = next((t for t in ("gold", "silver", "bronze") if thresholds[t+"_medal"]), None)
            row[arm] = dict(log_loss=float(loss), accuracy=float(np.mean(probs.argmax(axis=1) == y)),
                            reference_tier=tier, positions=placement(scores, Decimal(str(loss)), True))
        for arm in deltas:
            deltas[arm].append(errors["linear"]-errors[arm])
        results[seed] = dict(archived=prior["score"], choice=left["selection"][seed]["selected"], held=row)
    changes = {key: paired(gain) for key, gain in deltas.items()}
    passed = all(item["held"]["selected"]["log_loss"] < min(item["archived"],
                 item["held"]["linear"]["log_loss"]) for item in results.values())
    return dict(task=task, metric=history["metric"], population=files, classes=truth.shape[1]-1,
                answers=len(y), board=history["board"], board_rows=len(scores), grader=history["grader"],
                selected_pass=bool(passed and changes["selected"]["interval95"][0] > 0),
                results=results, reduction_vs_linear=changes)


def grade(root, reference, boards):
    frozen = audit(root)
    cases = {k: evaluate(root, reference, boards, k, frozen) for k in trial.CASES}
    receipt = dict(study="C80", evaluator=sha(Path(__file__)), previous=sha(REFERENCE),
                   scope="Reused populations. Later development experiment, no official agent rank.",
                   revision=read(REFERENCE)["revision"], frozen=frozen, cases=cases,
                   transfer_gate=all(item["selected_pass"] for item in cases.values()))
    pin(root / "grades.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("boards", type=Path)
    args = parser.parse_args()
    report = grade(args.root, args.reference, args.boards)
    print(json.dumps({name: dict(selected=[row["held"]["selected"]["log_loss"]
                                          for row in r["results"].values()],
                                 gain=r["reduction_vs_linear"]["selected"], passed=r["selected_pass"])
                      for name, r in report["cases"].items()}, indent=2))
