"""Freeze all three independent decisions before the first audit. Run as a module."""

import json
from pathlib import Path
import subprocess
import sys
import time

from threadpoolctl import threadpool_limits

from ml_system.auto import autopilot as ap, handoff, seal
from ml_system.studio.study import projection
from . import shift
from .run import data


def supervise(folder, mode, *args):
    with (folder / (mode + ".log")).open("xb") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "rigorml",
                "auto",
                "unattended",
                mode,
                folder / "study",
                *args,
            ],
            check=True,
            stdout=log,
        )


def freeze(folder, seed):
    folder.mkdir()
    x, card = data("digits", 14)
    card["seconds"] = 1200
    card["contract"]["seed"] = seed
    path = folder / "digits.csv"
    spec = folder / "task.json"
    x.to_csv(path, mode="x", index=False)
    seal.save(spec, card)
    supervise(
        folder,
        "start",
        path,
        spec,
        "--wall",
        "30m",
        "--reserve",
        "5m",
        "--native-trials",
        "2",
        "--native-time",
        "5m",
        "--effort",
        "quality",
    )
    root = folder / "study"
    with ap.writer(root):
        s = ap.read(root / "status.json")
        job = ap.check(root, s)
        shift.run(root / s["exchange"], folder)
        rows = [(k, shift.__file__, folder / (k + ".csv")) for k in ("pixel", "shift")]
        handoff.pin(root, job, s, rows)
        s["review_ended"] = time.time()
        ap.store(root, s)
        return s["native"]["receipt"]


def run(root):
    root.mkdir()
    with threadpool_limits(1):
        keys = {str(i): freeze(root / str(i), i) for i in (533, 534, 535)}
    receipt = seal.save(root / "locked.json", keys)
    print(receipt, flush=True)
    for k, key in seal.load(root / "locked.json", receipt).items():
        folder = root / k
        study = folder / "study"
        seal.load(study / "native/choice.json", key)
        supervise(folder, "finish")
        view = projection(study)
        if view["receipt"] != key:
            raise ValueError("Wrong result")
        r = ap.read(study / "native/audit.json")
        print(k, r["selected"], json.dumps(r["scores"]), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
