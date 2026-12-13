"""Read the pinned public BTCUSDT depth archive into session-aware best quotes. No trading APIs."""
import argparse
import io
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REVISION = "b8590b83452d7a32fbb274ff7741b6db000b3984"
BASE = "https://huggingface.co/datasets/predict-quant/binance-future-orderbook/resolve/" + REVISION
PARTS = ("05", "06", "07", "09", "10", "11", "12", "13", "14", "15", "16", "17")


def side(text, sign):
    # All rows in these files carry a complete 20-level array, including depthUpdate.
    rows = json.loads(text)
    if len(rows) != 20:
        raise ValueError("This reader expects 20-level snapshots")
    levels = [(float(price), float(size)) for price, size in rows]
    if any(not (0 < p < float("inf") and 0 < s < float("inf")) for p, s in levels):
        raise ValueError("Invalid book level")
    if any(sign*(p-q) <= 0 for (p, _), (q, _) in zip(levels, levels[1:])):
        raise ValueError("Unexpected level order")
    return (*levels[0], sum(s for p, s in levels[:5]))


def prepare(arg):
    root, part, download = arg
    path = root / (part + ".parquet")
    url = f"{BASE}/BTCUSDT/2026-03-{part}_BTCUSDT_depth20.parquet"
    if download and not path.exists():
        with urllib.request.urlopen(url, timeout=120) as r:
            raw = r.read(100 * 1024**2)
        pq.ParquetFile(io.BytesIO(raw))
        path.write_bytes(raw)
    df = pd.read_parquet(path, columns=["e","E","pu","u","bids","asks"])
    out = pd.DataFrame(dict(ms=df.E))
    if out.ms.isna().any() or not df.e.isin(["depthUpdate","snapshot"]).all():
        raise ValueError("Unknown event")
    for key, sign in [("bid", 1), ("ask", -1)]:
        vals = np.array([side(s, sign) for s in df.pop(key + "s")])
        out[[key, key+"_size", key+"_five"]] = vals
    # In file order. A reset, a missing predecessor, a backward clock or silence ends the segment.
    boundary = ((df.e == "snapshot") | (df.pu != df.u.shift()) |
                (df.E.diff() <= 0) | (df.E.diff() > 750))
    out["segment"] = boundary.cumsum()
    out.to_parquet(root / ("quotes-" + part + ".parquet"), index=False)
    return dict(part=part, url=url, sha256=sha256(path.read_bytes()).hexdigest(),
                rows=len(out), segments=int(boundary.sum()), crossed=int((out.ask <= out.bid).sum()),
                start=int(out.ms.min()), stop=int(out.ms.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(prepare, [(args.directory, p, args.download) for p in PARTS]))
    (args.directory / "sources.json").write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
