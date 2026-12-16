"""Run TRAIN first, retain the receipt separately, then grade on TEST."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import StratifiedKFold

from ..archive30 import evaluate
from ..roles.runner import run


ROOT = Path(__file__).parent
PLAN = json.loads((ROOT / "protocol.json").read_bytes())
NAMES = PLAN["tasks"]
ARMS = ("plain", "minimal", "moments")
HASHES = dict(row.split() for row in (ROOT / "hashes.txt").read_text().splitlines())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest():
    if list(HASHES) != NAMES or len(NAMES) != 10:
        raise ValueError("Unexpected panel")
    return {
        f: digest(ROOT / f)
        for f in ("protocol.json", "hashes.txt", "study.py", "moments.txt")
    } | {
        "runner": digest(ROOT.parent / "roles" / "runner.py"),
        **{
            k: hashlib.sha256(evaluate.recipes()[k].encode()).hexdigest()
            for k in ARMS[:2]
        },
    }


def download(folder):
    folder.mkdir(mode=0o700)
    for name in NAMES:
        if not name.isalnum():
            raise ValueError("Unexpected name")
        path = folder / (name + ".zip")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-filesize",
                "80000000",
                "--max-time",
                "90",
                "--retry",
                "2",
                PLAN["source"] + path.name,
                "-o",
                str(path),
            ],
            check=True,
        )
        if digest(path) != HASHES[name]:
            raise ValueError(f"{name} changed")


def load(folder, name, side):
    path = folder / (name + ".zip")
    if digest(path) != HASHES[name]:
        raise ValueError(f"{name} changed")
    raw, labels = [], []
    with ZipFile(path) as z:
        info = z.getinfo(f"{name}_{side}.ts")
        if info.file_size > 100_000_000:
            raise ValueError("Unexpected size")
        with z.open(info) as f:
            for line in f:
                if line.strip().lower() == b"@data":
                    break
            for line in f:
                if not line.strip() or line.lstrip().startswith(b"#"):
                    continue
                *channels, label = line.strip().split(b":")
                raw.append([list(map(float, c.split(b","))) for c in channels])
                labels.append(label.strip())
    x = np.array(raw, dtype=float)
    if x.ndim != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite rectangular series")
    return x, np.array(labels)


def fit(x, y, q):
    scripts = evaluate.recipes()
    scripts["moments"] = (
        f"CHANNELS = {x.shape[1]}\n" + (ROOT / "moments.txt").read_text()
    )
    inputs = (x.reshape(len(x), -1), y, q.reshape(len(q), -1))
    records = {}
    for key in ARMS:
        r = run("classification", inputs, scripts[key])
        if "failure" not in r:
            p = np.asarray(r["prediction"])
            if p.shape != (len(q),) or not np.isin(p, y).all():
                r.pop("prediction")
                r["failure"] = "invalid labels"
            else:
                r["prediction"] = p.astype(int).tolist()
        records[key] = r
    return records


def paired(reference, alternative):
    if reference is None or alternative is None:
        return {"eligible": False}
    d = alternative.astype(float) - reference
    return {
        "eligible": bool(d.mean() > d.std(ddof=1) / np.sqrt(len(d))),
        "better": int((d > 0).sum()),
        "worse": int((d < 0).sum()),
        "correct": int(alternative.sum()),
    }


def decide(folds):
    correct = {}
    for arm in ARMS:
        if any("failure" in f["runs"][arm] for f in folds):
            correct[arm] = None
        else:
            correct[arm] = np.concatenate(
                [np.equal(f["runs"][arm]["prediction"], f["truth"]) for f in folds]
            )
    votes = {k: paired(correct["plain"], correct[k]) for k in ARMS[1:]}

    def select(keys):
        return max(
            (k for k in keys if votes[k]["eligible"]),
            key=lambda k: votes[k]["correct"],
            default="plain",
        )

    return {
        "votes": votes,
        "selected": {
            "guide_switch": select(["minimal"]),
            "moment_switch": select(["moments"]),
            "joint": select(ARMS[1:]),
        },
    }


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(digest(path), flush=True)


def freeze(folder, path):
    record = {"manifest": manifest(), "tasks": {}}
    for name in NAMES:
        x, v = load(folder, name, "TRAIN")
        labels, y = np.unique(v, return_inverse=True)
        if np.bincount(y).min() < 3:
            raise ValueError("Need three examples per class")
        folds = []
        for i, j in StratifiedKFold(3, shuffle=True, random_state=68).split(x, y):
            folds.append(
                {
                    "indices": j.tolist(),
                    "truth": y[j].tolist(),
                    "runs": fit(x[i], y[i], x[j]),
                }
            )
        record["tasks"][name] = {
            "shape": x.shape,
            "classes": len(labels),
            "folds": folds,
            **decide(folds),
        }
        print(name, "frozen", flush=True)
    save(path, record)


def grade(folder, path, expected, out):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("Frozen decisions changed")
    plan = json.loads(content)
    if set(plan["tasks"]) != set(NAMES) or plan["manifest"] != manifest():
        raise ValueError("Different plan or implementation")
    record = {"receipt": expected, "tasks": {}}
    for name in NAMES:
        d = plan["tasks"][name]
        if d["selected"] != decide(d["folds"])["selected"]:
            raise ValueError(name)
        x, v = load(folder, name, "TRAIN")
        labels, y = np.unique(v, return_inverse=True)
        q, t = load(folder, name, "TEST")
        if q.shape[1:] != x.shape[1:] or not np.isin(t, labels).all():
            raise ValueError("Unknown format or label")
        results = fit(x, y, q)
        record["tasks"][name] = {
            "truth": np.searchsorted(labels, t).tolist(),
            "runs": results,
        }
        print(name, "graded", flush=True)
    save(out, record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    opt = cli.add_mutually_exclusive_group(required=True)
    opt.add_argument("--download", action="store_true")
    opt.add_argument("--freeze", type=Path)
    opt.add_argument("--grade", type=Path)
    cli.add_argument("--expect")
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    if a.download:
        download(a.folder)
    elif a.freeze:
        freeze(a.folder, a.freeze)
    elif a.expect and a.out:
        grade(a.folder, a.grade, a.expect, a.out)
    else:
        cli.error("--grade requires --expect and --out")
