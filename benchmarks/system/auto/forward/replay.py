"""Recreate datasets, predictions and scores in an empty temporary directory."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from ml_system.paired import contributions, summarize

HERE = Path(__file__).resolve().parent
LOCK = "5d63850d7b5381bf58babed142abe9ab7cc95bec35673b7debe2a092e6dfd41e"


def command(directory, script):
    return subprocess.check_output([sys.executable, script], cwd=directory, text=True, timeout=60)


def replay(root):
    paths = (HERE / "frozen.txt").read_bytes()
    if sha256(paths).hexdigest() != LOCK:
        raise ValueError("Changed original lock")
    manifest = {s[66:]: s[:64] for s in paths.decode().splitlines()}
    for name in (
        "make.py",
        "brief.txt",
        "protocol.txt",
        "data-lock.json",
        "ridge/solve.py",
        "grove/solve.py",
        "stream/solve.py",
    ):
        body = (HERE / name).read_bytes()
        if name == "stream/solve.py":
            # Restore a single trailing ASCII space removed for git diff --check.
            body = body.replace(b"'confident errors',\n", b"'confident errors', \n")
        if sha256(body).hexdigest() != manifest[name]:
            raise ValueError("Changed method or protocol")
    for script in ("make.py", "grade.py"):
        shutil.copyfile(HERE / script, root / script)
    inputs = command(root, "make.py")
    (root / "data-lock.json").write_text(inputs)
    input_match = json.loads(inputs) == json.loads((HERE / "data-lock.json").read_bytes())
    original = json.loads((HERE / "scores.json").read_bytes())
    matches = {}
    for arm in original:
        folder = root / arm
        folder.mkdir()
        shutil.copyfile(HERE / arm / "solve.py", folder / "solve.py")
        for f in (root / "tasks").glob("*.csv"):
            shutil.copyfile(f, folder / f.name)
        command(folder, "solve.py")
        matches[arm] = sum(
            sha256((folder / (k + ".csv")).read_bytes()).hexdigest() == manifest[arm + "/" + k + ".csv"]
            for k in "abc"
        )
    scores = json.loads(command(root, "grade.py"))
    for arm in original:
        for key in "abc":
            np.testing.assert_allclose(original[arm][key], scores[arm][key], atol=1e-6, rtol=0)
    comparisons = {}
    for task in "abc":
        target = np.load(root / "tasks" / (task + ".npy"), allow_pickle=False)
        metric = "log_loss" if task == "a" else "rmse"
        units = pd.read_csv(root / "tasks" / "c_query.csv").batch if task == "c" else np.arange(len(target))

        def loss(arm):
            x = pd.read_csv(root / arm / (task + ".csv")).to_numpy()
            return contributions(x if task == "a" else x[:, 0], target, metric, [0, 1, 2])

        comparisons[task] = {
            r: summarize(loss(r), loss("grove"), units, metric) for r in ("ridge", "stream")
        }
    return dict(
        comparisons=comparisons,
        exact_input_hashes=input_match,
        byte_identical_predictions=matches,
        scores=scores,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(replay(Path(tmp)), indent=2))
