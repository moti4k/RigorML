"""First freeze predictions rules on five UCR training splits. Grade with an explicit seal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
from ml_system import endurance as e, specialist as s
from .repair_data import series_frame

SOURCES = {
    "HouseTwenty": "22695841c256be5c20c921ce6c0e2a4e822d4ab6713d02f4ac6382afb53f41c9",
    "ShapeletSim": "9cc80688580f04cbea11d9c14d6c0a2bae81250c484520a5f98ea38e47afcdf0",
    "Wafer": "06032db83b3f6f3f39ef4b65433061dde9b2593b956caa1ad1ae9ad260a36be4",
    "SemgHandGenderCh2": "07adf8df8d849abbafc62a9efe4dc1723ef2fadd223b8737b110ba11742042e1",
    "WormsTwoClass": "0aee2c063edb4e226fb5e2eb5cf95154c2ac63b595dd219bdfb0576a9cfe2c33"
}
SEEDS = (173, 421, 877)
BUDGETS = (1, 4, 8, 16)


def wave(folder, name, part):
    path = folder / (name + ".zip")
    if sha256(path.read_bytes()).hexdigest() != SOURCES[name]:
        raise ValueError("Check archive version")
    with zipfile.ZipFile(path) as z:
        a = series_frame(z, name + "_" + part)
    y = a.pop("__class").to_numpy()
    return a.to_numpy(dtype="f"), y


def one(job):
    source, dest, name, seed, frozen = job
    x, y = wave(source, name, "TRAIN")
    classes, labels = np.unique(y, return_inverse=True)
    key = f"{name}-{seed}"
    study = s.study(x, labels, dest / key, seed, max(BUDGETS), SOURCES[name])
    steps = [study["path"][i-1] for i in BUDGETS]
    summary = dict(receipt=e.digest(study), choices=steps, development_control=study["control"])
    if frozen is None:
        print(key, "locked", flush=True)
        return key, summary
    if frozen[key] != summary:
        raise ValueError("Changed development result")
    z, t = wave(source, name, "TEST")
    if not np.array_equal(classes, np.unique(t)):
        raise ValueError("Changed classes")
    targets = np.searchsorted(classes, t)
    # Sensitivity to exact copies of training features, ignoring labels.
    seen = {a.tobytes() for a in x}
    distinct = np.array([a.tobytes() not in seen for a in z])
    report = {}
    for pick in sorted({0} | {r["candidate"] for r in steps}):
        p = s.refit(x, labels, z, study, seed, pick)
        def grade(mask):
            if len(np.unique(targets[mask])) < 2:
                return None
            return e.measure(targets[mask], p[mask], "balanced_accuracy")
        report[str(pick)] = dict(all=grade(slice(None)), distinct=grade(distinct))
    return key, dict(scores=report, test=len(z), train=len(x), overlap=int((~distinct).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--download", action="store_true")
    p.add_argument("--grade-lock")
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    if a.download:
        a.source.mkdir(parents=True, exist_ok=True)
        for name, expected in SOURCES.items():
            dest = a.source / (name + ".zip")
            if dest.exists():
                continue
            url = f"https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip"
            with urllib.request.urlopen(url, timeout=100) as r:
                body = r.read(32*1024**2)
            if sha256(body).hexdigest() != expected:
                raise ValueError("Unexpected archive")
            with dest.open("xb") as f:
                f.write(body)
    driver = sha256(Path(__file__).read_bytes()).hexdigest()
    receipt = a.dest / "waveform-lock.json"
    frozen = None
    if a.grade_lock:
        raw = receipt.read_bytes()
        if sha256(raw).hexdigest() != a.grade_lock or json.loads(raw)["driver"] != driver:
            raise ValueError("Check study seal")
        frozen = json.loads(raw)["trials"]
    jobs = [(a.source, a.dest, n, seed, frozen) for n in SOURCES for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        trials = dict(pool.map(one, jobs))
    if a.grade_lock:
        e.lock(a.dest / "waveform-held.json", dict(seal=a.grade_lock, trials=trials))
    else:
        e.lock(receipt, dict(driver=driver, trials=trials))
        print(sha256(receipt.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
