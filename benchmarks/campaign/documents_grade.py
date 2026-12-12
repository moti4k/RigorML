"""Grade the frozen C82 exports, audit target overlap, and pair RMSE by clean template."""
import argparse
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import documents_trial as trial
from .mle_spooky_trial import verified_board
from benchmarks.release.compare import placement
from ml_system.campaign.mle_replay import official, verify
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.temporal_run import pin

REPORT = trial.HERE/"reports/mle-documents-c82.json"


def audit(root, plan):
    frozen = read(root/"frozen.json")
    if trial.snapshot(root) != frozen:
        raise ValueError("Frozen experiment changed")
    expected = {str(seed) for seed in plan["seeds"]}
    if (set(frozen["decisions"]) != expected
            or set(frozen["predictions"]) != {f"{s}.npy" for s in expected | {"local"}}):
        raise ValueError("Incomplete exports")
    for d in frozen["decisions"].values():
        if (d["selected"] != min(plan["selection"], key=d["rmse"].get)
                or d["diagnostics"]["group"]["same_template"]):
            raise ValueError("Invalid training split or changed selection")
    return frozen


def template_groups(root, truth):
    """The grader alone computes overlap of held targets and training templates."""
    public = root/"data/public"
    train = {trial.template(trial.model.values(f)) for f in (public/"train_cleaned").glob("*.png")}
    templates, starts, total = [], [], 0
    for f in sorted((public/"test").glob("*.png")):
        with Image.open(f) as page:
            w, h = page.size
        target = truth.iloc[total:total+h*w]
        if (target["id"].iat[0] != f"{f.stem}_1_1" or target["id"].iat[-1] != f"{f.stem}_{h}_{w}"):
            raise ValueError("Different page order")
        templates.append(trial.template(target["value"].to_numpy().reshape(h, w)))
        starts.append(total)
        total += h*w
    if len(truth) != total:
        raise ValueError("Unexpected target length")
    return np.array(starts), np.array(templates), np.isin(templates, list(train))


def contrast(base, errors, counts, groups, seed, draws):
    units, idx = np.unique(groups, return_inverse=True)
    total = np.bincount(idx, weights=counts)
    before, after = [np.bincount(idx, weights=a) for a in (base, errors)]
    sample = np.random.default_rng(seed).integers(len(units), size=(draws, len(units)))
    size = total[sample].sum(axis=1)
    delta = np.sqrt(before[sample].sum(axis=1)/size) - np.sqrt(after[sample].sum(axis=1)/size)
    return dict(mean=float(np.sqrt(base.sum()/counts.sum())-np.sqrt(errors.sum()/counts.sum())),
                interval95=np.quantile(delta, [.025, .975]).tolist())


def grade(root, reference):
    task, plan = read(trial.TASK), read(trial.SPEC)
    frozen = audit(root, plan)
    module = official(reference, task, "grade")
    from mlebench.grade_helpers import Grader
    from mlebench.utils import load_answers, read_csv
    csv = verified_board(reference, task, root/"board.csv")
    board = pd.read_csv(csv)
    scores = [Decimal(str(x)) for x in board["score"]]
    grader = Grader(task["metric"], f"mlebench.competitions.{task['task']}.grade:grade")
    if not grader.is_lower_better(board):
        raise ValueError("Unexpected metric direction")
    for side in ("public", "private"):
        verify(root/"data"/side, task["prepared_md5"][side])
    truth = load_answers(root/"data/private/answers.csv")
    sample = read_csv(root/"data/public/sampleSubmission.csv")
    if not truth["id"].equals(sample["id"]) or list(sample) != ["id", "value"]:
        raise ValueError("Row or column order changed")
    starts, groups, seen = template_groups(root, truth)
    counts = np.diff(np.append(starts, len(truth)))
    rows = {}
    residuals = {}
    for key in ["local", *frozen["decisions"]]:
        vector = np.load(root/"export"/(key+".npy"), allow_pickle=False).astype(float)
        if (vector.shape != (len(sample),) or not np.isfinite(vector).all()
                or vector.min() < 0 or vector.max() > 1):
            raise ValueError("Invalid exported vector")
        sample["value"] = vector
        score = grader(sample, truth)
        err = np.add.reduceat((vector - truth["value"].to_numpy())**2, starts)
        if round(float(np.sqrt(err.sum()/counts.sum())), 5) != score:
            raise ValueError("Independent RMSE disagrees with grader")
        thresholds = grader.rank_score(score, board)
        tier = next((t for t in ("gold", "silver", "bronze") if thresholds[t+"_medal"]), None)
        residuals[key] = err
        row = dict(rmse=score, reference_tier=tier, positions=placement(scores, Decimal(str(score)), True),
                   unseen_rmse=float(np.sqrt(err[~seen].sum()/counts[~seen].sum())) if not seen.all() else None)
        if key != "local":
            row["gain"] = contrast(residuals["local"], err, counts, groups, int(key),
                                   plan["bootstrap_by_clean_page"])
        print(key, row, flush=True)
        rows[key] = row
    passed = all(rows[k]["rmse"] < rows["local"]["rmse"] and rows[k]["gain"]["interval95"][0] > 0
                 for k in frozen["decisions"])
    report = dict(study="C82", revision=task["mlebench_commit"], task=task["task"], metric=task["metric"],
                  frozen=frozen, board=sha(csv), teams=len(scores), grader=sha(Path(module.__file__)),
                  evaluator=sha(Path(__file__)), answers=len(truth), pages=len(groups),
                  templates=len(set(groups)), pages_seen=int(seen.sum()), rows=rows,
                  thresholds={k: float(v) for k, v in thresholds.items() if k.endswith("_threshold")},
                  pass_vs_local=passed, scope="Local pilot. Audit template overlap before interpreting the held score.")
    pin(root/"grades.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    result = grade(args.root, args.reference)
    print(json.dumps({k: v for k, v in result.items() if k not in ("frozen", "rows")}, indent=2))
