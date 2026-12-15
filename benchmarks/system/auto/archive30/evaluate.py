"""Refit the reviewed programs in the Linux study runner. Never execute archives."""

from collections import defaultdict
import hashlib, json, sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from benchmarks.system.auto.roles.runner import run
from .fetch import ROOT, NAMES, digest


def recipes():
    sources = {}
    authors = json.loads((ROOT / "authors.json").read_bytes())
    if digest(ROOT / "registry.json") != authors["registry"] or set(
        authors["costs"]
    ) != {"plain", "minimal", "evidence", "analogy"}:
        raise ValueError("Changed archive study")
    for name, row in authors["costs"].items():
        script = ROOT / (name + ".txt")
        if digest(script) != row["code"]:
            raise ValueError("Recipe changed")
        sources[name] = script.read_text()
    return sources


def family(key):
    return (
        "Cricket"
        if key.startswith("Cricket")
        else "Phalanx"
        if "Phalanx" in key
        else key
    )


def compare(result):
    if set(result) != set(NAMES):
        raise ValueError("Incomplete panel")
    summary = {}
    for arm in recipes():
        groups = defaultdict(list)
        cost = 0
        failures = 0
        differences = []
        for name, rows in result.items():
            r = rows[arm]
            if not 0 <= r["score"] <= 1 or ("failure" in r and r["score"]):
                raise ValueError("Invalid score")
            groups[family(name)].append(r["score"])
            cost += r["cpu_s"]
            failures += int("failure" in r)
            differences.append(r["score"] - rows["plain"]["score"])
        # Exploratory paired interval. A group receives one vote, regardless of axis count.
        paired = defaultdict(list)
        for key, row in sorted(result.items()):
            paired[family(key)].append(row[arm]["score"] - row["plain"]["score"])
        delta = np.asarray([np.mean(values) for values in paired.values()])
        samples = (
            np.random.default_rng(42).choice(delta, size=(10000, len(delta))).mean(1)
        )
        summary[arm] = dict(
            family_delta_interval=np.quantile(samples, [0.025, 0.975]).tolist(),
            accuracy=float(np.mean([r[arm]["score"] for r in result.values()])),
            families=len(groups),
            family_accuracy=float(np.mean([np.mean(v) for v in groups.values()])),
            failures=failures,
            cpu_seconds=round(cost, 3),
            wins=sum(x > 0 for x in differences),
            ties=differences.count(0),
            losses=sum(x < 0 for x in differences),
        )
    return summary


def grade(folder, out):
    return _grade(folder, out, recipes())


def _grade(folder, out, scripts, *, hashes=None):
    if hashes is None:
        hashes = dict(r.split() for r in (ROOT / "hashes.txt").read_text().splitlines())
        if list(hashes) != NAMES:
            raise ValueError("Unexpected archive order")
    result = {}
    for i, name in enumerate(hashes):
        file = folder / (name + ".zip")
        if digest(file) != hashes[name]:
            raise ValueError(name)
        with ZipFile(file) as z:
            fit, test = [
                np.loadtxt(z.open(f"{name}_{part}.txt")) for part in ("TRAIN", "TEST")
            ]
        if not (np.isfinite(fit).all() and np.isfinite(test).all()):
            raise ValueError(name)
        inputs = (fit[:, 1:], fit[:, 0], test[:, 1:])
        rows = {}
        order = list(scripts)
        j = i % len(order)
        for arm in order[j:] + order[:j]:
            row = run("classification", inputs, scripts[arm])
            pred = np.asarray(row.pop("prediction", None))
            row["score"] = 0.0
            if "failure" not in row:
                if pred.shape != (len(test),) or not np.isin(pred, fit[:, 0]).all():
                    row["failure"] = "invalid labels"
                else:
                    row.update(
                        score=float(np.mean(pred == test[:, 0])),
                        digest=hashlib.sha256(pred.astype("<f8").tobytes()).hexdigest(),
                    )
            rows[arm] = row
        print(name, {k: round(v["score"], 4) for k, v in rows.items()}, flush=True)
        result[name] = rows
        with (out / (name + ".json")).open("x") as stream:
            json.dump(rows, stream)
    return result


if __name__ == "__main__":
    if len(sys.argv) == 1:
        result = json.loads((ROOT / "results.json").read_bytes())
    else:
        folder, out = map(Path, sys.argv[1:])
        out.mkdir()
        result = grade(folder, out)
        (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(compare(result), indent=2))
