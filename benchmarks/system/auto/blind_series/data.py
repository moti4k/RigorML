"""One-way export of training histories. Never provide this module's raw root to a solver."""

from pathlib import Path
import argparse
import warnings
import json
from zipfile import ZipFile
from urllib.request import urlopen
import numpy as np
from ml_system.auto import seal

PINS = Path(__file__).with_name("sources.json")
TRANSFER = {
    "cif_2016": (12, None),
    "hospital": (12, 12),
    "tourism_quarterly": (4, 8),
    "tourism_yearly": (1, 4),
}


def fetch(path, key, download=False):
    ref = json.loads(PINS.read_bytes())[key]
    source = path / ref["file"]
    if download and not source.exists():
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        with urlopen(ref["url"], timeout=60) as r:
            body = r.read(8_000_000)
        if seal.sha256(body).hexdigest() != ref["sha256"]:
            raise ValueError("Different source")
        with source.open("xb") as f:
            f.write(body)
    if seal.sha(source) != ref["sha256"]:
        raise ValueError("Unexpected revision")
    return source


def load_rda(path):
    import rdata

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Missing constructor.*")
        return rdata.read_rda(path)


def cases(root, key, labels=False, download=False):
    path = fetch(root, key, download)
    if key == "m3":
        archive = load_rda(path)["M3"]
        if len(archive) != 3003:
            raise ValueError("Missing series")
        for uid, row in archive.items():
            n, h = int(row["n"].item()), int(row["h"].item())
            freq = {"YEARLY": 1, "QUARTERLY": 4, "MONTHLY": 12, "OTHER": 1}[
                row["period"].item()
            ]
            x = np.asarray(row["x"], dtype=float)
            if uid != row["sn"].item() or len(x) != n:
                raise ValueError("Unexpected series metadata")
            yield (
                str(uid),
                str(row["period"].item()),
                freq,
                h,
                x,
                np.asarray(row["xx"], float) if labels else None,
            )
    else:
        freq, h = TRANSFER[key]
        with ZipFile(path) as z:
            (fn,) = [f for f in z.namelist() if f.endswith(".tsf")]
            records = z.read(fn).decode("cp1252").split("@data")[1].strip().splitlines()
        for line in records:
            uid, attr, values = line.strip().split(":")
            window = h if h else int(attr)
            x = np.asarray(values.split(","), dtype=float)
            yield uid, key, freq, window, x[:-window], x[-window:] if labels else None


def history(root, key, download=False):
    records = [
        dict(id=uid, group=group, period=p, horizon=h, values=x.tolist())
        for uid, group, p, h, x, _ in cases(root, key, False, download)
    ]
    if len(records) != len({r["id"] for r in records}):
        raise ValueError("Duplicate id")
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=["m3", *TRANSFER])
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    print(seal.save(a.out, history(a.raw, a.key, a.fetch)))
