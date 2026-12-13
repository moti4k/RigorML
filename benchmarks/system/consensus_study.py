"""C105. Lock both repeats for all tasks before inspecting any held target."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ml_system import solve
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.stability import freeze

from .feature_confirmation import inputs

SPEC = Path(__file__).with_name("consensus-c105.json")
ARMS = ("calibrated", "unscaled", "transfer", "original", "incumbent", "pooled")


def keys():
    spec = read(SPEC)
    return {f"{name}-{seed}": (name, seed) for name in spec["cases"]
            for seed in (spec["seed"], spec["repeat"])}


def start(root, workers, hide):
    tasks = inputs(root, SPEC, "c105")
    plans = {}
    for key, (name, seed) in keys().items():
        plan = dict(tasks[name]["contract"], search=dict(seed=seed, max_fits=12))
        plans[key] = plan
        freeze(root / (key + ".json"), plan)
    freeze(root / "design.json", dict(plans=plans, spec=sha(SPEC), code=sha(Path(__file__)), sources=solve.sources()))

    def lock(key):
        name, _ = keys()[key]
        location = root / "runs" / key / "run"
        if (location / "result.json").exists():
            raise ValueError("Already graded")
        masks = [root / "raw", *hide] + [root / f"{n}.csv" for n in tasks if n != name]
        masks.extend(other for other in (root / "runs").iterdir()
                     if other.is_dir() and other.name in plans and other != location.parent)
        solve.run(root / (key + ".json"), root / (name + ".csv"), location, hide=masks,
                  strategy="consensus", defer=True)
        print("locked", key, flush=True)
        return key, sha(location / "solve-lock.json")

    (root / "runs").mkdir(exist_ok=True)
    # Pre-create stable per-job parents so masks include the other repeat, even on a restart.
    for key in plans:
        (root / "runs" / key).mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        locks = dict(pool.map(lock, plans))
    freeze(root / "locked.json", dict(design=sha(root / "design.json"), locks=locks))


def finish(root, out):
    frozen = read(root / "locked.json")
    design = read(root / "design.json")
    if (frozen["design"] != sha(root / "design.json") or design["spec"] != sha(SPEC)
            or design["code"] != sha(Path(__file__)) or design["sources"] != solve.sources()
            or frozen["locks"] != {k: sha(root / "runs" / k / "run/solve-lock.json") for k in keys()}):
        raise ValueError("Changed experiment")
    rows = {}
    for key in keys():
        folder = root / "runs" / key / "run"
        report = solve.grade(folder)
        outputs = read(folder / "solution/receipt.json")["outputs"]
        for role in ("calibrated", "selected"):
            before, after = [pd.read_parquet(folder / f"solution/{n}.parquet")["decision"]
                             for n in ("unscaled", role)]
            if not before.equals(after):
                raise ValueError("Changed decisions")
        rows[key] = dict(fits=report["fits"], scores=report["scores"], rows=report["held_rows"],
                         split=report["split"], isolation=report["isolation"], consensus=report["consensus"],
                         outputs=outputs, lock=report["freeze"], changed_decisions=0)
    freeze(out, dict(spec=sha(SPEC), sources=design["sources"], script=design["code"], panels=rows,
                     summary=summarize(rows)))


def summarize(rows):
    if (set(rows) != set(keys()) or any(r["fits"] != 12 or r["changed_decisions"] or
            set(r["scores"]) != set(ARMS) | {"selected"} or r["isolation"] not in ("macos", "linux")
            or min(r["consensus"]["candidate_gains"]) < -1e-12 and r["consensus"]["outcome"] == "apply"
            for r in rows.values())):
        raise ValueError("Missing or invalid panels")
    names = list(read(SPEC)["cases"])
    draws = np.random.default_rng(105).integers(len(names), size=(10000, len(names)))
    result = {}
    for arm in ARMS:
        diff = np.array([np.mean([rows[k]["scores"][arm] - rows[k]["scores"]["selected"]
                                  for k, (group, _) in keys().items() if group == n]) for n in names])
        if not np.isfinite(diff).all():
            raise ValueError("Invalid scores")
        result[arm] = dict(wins=int((diff > 1e-12).sum()), losses=int((diff < -1e-12).sum()),
                           ties=int((abs(diff) <= 1e-12).sum()), mean_gain=float(diff.mean()),
                           interval=np.quantile(diff[draws].mean(axis=1), [.025, .975]).tolist(),
                           gains=dict(zip(names, diff.tolist())))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--hide", type=Path, action="append", default=[])
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--grade", type=Path)
    args = cli.parse_args()
    if args.grade:
        finish(args.root.resolve(), args.grade)
    else:
        start(args.root.resolve(), args.workers, args.hide)

