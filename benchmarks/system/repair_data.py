"""Download public classification data and separate the evaluation files before modelling."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

SERIES = """ItalyPowerDemand ECG200 Coffee GunPoint Beef CBF DistalPhalanxOutlineCorrect
SonyAIBORobotSurface1 TwoLeadECG Trace Plane OliveOil OSULeaf ArrowHead FaceFour MoteStrain
DiatomSizeReduction Chinatown BME UMD PowerCons SmoothSubspace ECGFiveDays Symbols SwedishLeaf
SyntheticControl SonyAIBORobotSurface2 ProximalPhalanxOutlineCorrect MiddlePhalanxOutlineCorrect
GunPointAgeSpan GunPointMaleVersusFemale GunPointOldVersusYoung Ham Herring Fish BirdChicken
BeetleFly MedicalImages Lightning2 Yoga""".split()
TABLES = [3, 11, 12, 14, 15, 16, 18, 22, 23, 28, 29, 31, 37, 44, 50, 151, 188, 307,
          1049, 1063, 1068, 1510, 1462, 1464]
TASKS = SERIES + [f"openml-{i}" for i in TABLES]
SEED = 271828


def series_frame(archive, name):
    lines = archive.read(name + ".ts").decode("utf-8-sig").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().lower() == "@data")
    pairs = [s.rsplit(":", 1) for s in lines[start+1:] if s.strip() and not s.startswith("#")]
    matrix = np.array([s.split(",") for s, _ in pairs], dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Expected finite equal-length sequences")
    df = pd.DataFrame(matrix).rename(columns=str)
    df["__class"] = [s.strip() for _, s in pairs]
    return df


def load_source(task, root):
    if task in SERIES:
        url = f"https://www.timeseriesclassification.com/aeon-toolkit/{task}.zip"
        with urllib.request.urlopen(url, timeout=90) as r:
            raw = r.read(64 * 1024**2)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            return (series_frame(z, task+"_TRAIN"), series_frame(z, task+"_TEST"),
                    dict(kind="series", source=url, sha256=sha256(raw).hexdigest()))
    number = int(task.split("-")[1])
    data = fetch_openml(data_id=number, as_frame=True, parser="pandas", data_home=str(root / "arff"))
    df = data.data.copy()
    # Do not expose a source-wide categorical vocabulary to fold transforms.
    for col in df:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(object)
    df["__class"] = np.asarray(data.target, dtype=str)
    train, test = train_test_split(df, test_size=.25, random_state=SEED, stratify=df["__class"])
    return train, test, dict(kind="table", source=f"https://www.openml.org/d/{number}",
                             dataset=data.details["name"], md5=data.details["md5_checksum"])


def prepare(task, root):
    meta = root / "meta" / (task + ".json")
    if meta.exists():
        return
    try:
        train, test, info = load_source(task, root)
        for part, frame in [("fit", train), ("sealed", test)]:
            p = root / part / (task + ".parquet")
            frame.reset_index(drop=True).to_parquet(p)
            info[part] = sha256(p.read_bytes()).hexdigest()
        meta.write_text(json.dumps(info, sort_keys=True))
        print("ready", task, len(train), len(test), flush=True)
    except Exception as exc:
        print("failed", task, type(exc).__name__, str(exc)[:155], flush=True)


def collect(root):
    for part in ["fit", "sealed", "meta"]:
        (root / part).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda t: prepare(t, root), TASKS))
    missing = [t for t in TASKS if not (root / "meta" / (t+".json")).is_file()]
    if missing:
        raise SystemExit(f"Retry missing inputs: {missing}")


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
