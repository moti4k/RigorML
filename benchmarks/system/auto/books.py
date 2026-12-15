"""Download only explicitly requested, hash-pinned public depth files. No trading APIs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from benchmarks.system.btc_data import BASE, side

ROOT = Path(__file__).parent
FILES = json.loads((ROOT / "inputs.json").read_bytes())


def load(folder, item, download):
    key = item["file"]
    path = folder / key
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() and download:
        for i in range(3):
            try:
                with urlopen(f"{BASE}/{key}", timeout=120) as stream:
                    raw = stream.read(item["bytes"] + 1)
                if len(raw) != item["bytes"] or sha256(raw).hexdigest() != item["sha256"]:
                    raise ValueError(f"Unverified download for {key}")
                path.write_bytes(raw)
                break
            except OSError:
                if i == 2:
                    raise
                time.sleep(2**i)
    if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Unverified source {key}")
    return path


def prepare(args):
    folder, item, download = args
    path = load(folder, item, download)
    dst = path.with_suffix(".quotes.parquet")
    if (
        dst.exists()
        and dst.with_suffix(".sha256").is_file()
        and sha256(dst.read_bytes()).hexdigest() == dst.with_suffix(".sha256").read_text()
    ):
        return path.name + " reused"
    frames = []
    for part in pq.ParquetFile(path).iter_batches(
        batch_size=16384, columns=["e", "E", "pu", "u", "bids", "asks"]
    ):
        batch = part.to_pandas()
        if batch.E.isna().any() or not batch.e.isin(["depthUpdate", "snapshot"]).all():
            raise ValueError("Invalid clock or message")
        result = pd.DataFrame(dict(ms=batch.E, reset=batch.e.eq("snapshot"), prev=batch.pu, last=batch.u))
        for key, sign in [("bid", 1), ("ask", -1)]:
            # Dataset-specific representation. Native exchange deltas require reconstruction first.
            result[[key, key + "_size", key + "_five"]] = np.array(
                [side(s, sign) for s in batch[key + "s"]]
            )
        frames.append(result)
    df = pd.concat(frames, ignore_index=True)
    delta = df.ms.diff()
    df["segment"] = (
        df.pop("reset") | (df.pop("prev") != df.pop("last").shift()) | (delta <= 0) | (delta > 750)
    ).cumsum()
    df.to_parquet(dst, index=False)
    dst.with_suffix(".sha256").write_text(sha256(dst.read_bytes()).hexdigest())
    return f"{path.name} {len(df)} rows {df.ms.iloc[0]}–{df.ms.iloc[-1]}"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--download", action="store_true")
    cli.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for msg in pool.map(prepare, [(args.folder, i, args.download) for i in FILES]):
            print(msg, flush=True)
