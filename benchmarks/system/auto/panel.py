"""Prepare four independent streams. Commit every decision before opening the first audit."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ml_system.auto import market
from ml_system.auto.seal import load, save, sha, source

from .books import FILES, ROOT

CARD = Path(__file__).resolve().parents[3] / "examples/auto/market.json"
SYMBOLS = sorted({Path(item["file"]).parent.name for item in FILES})


def inputs():
    return {
        p.name: sha(p)
        for p in [
            CARD,
            ROOT / "inputs.json",
            ROOT / "PROTOCOL.md",
            ROOT / "books.py",
            Path(__file__),
            ROOT.parent / "btc_data.py",
        ]
    }


def normalize(df, cutoff):
    """Preserve arrival order. Invalidate the ambiguous clock and break at the next usable tick."""
    if not df.ms.between(0, 2**52).all():
        raise ValueError("Unexpected timestamp")
    df = df.astype({"ms": "int64"})
    n = len(df)
    if cutoff is not None:
        df = df.loc[df.ms < cutoff].copy()
    high = df.ms.cummax()
    later = df.ms.gt(high.shift()) | high.shift().isna()
    keep = df.loc[later].copy()
    ambiguous = keep.ms.isin(high.loc[~later])
    keep.loc[ambiguous, "bid"] = 0.0
    keep["segment"] = keep.segment + ambiguous.cumsum().shift(1, fill_value=0)
    return keep, dict(
        raw=n,
        overlap=n - len(df),
        disorder=len(df) - len(keep),
        invalidated=int(ambiguous.sum()),
        first_ms=int(keep.ms.iloc[0]),
        last_ms=int(keep.ms.iloc[-1]),
        rows=len(keep),
    )


def prepare(folder, root):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    details = {}
    for symbol in SYMBOLS:
        files = sorted(
            (folder / item["file"]).with_suffix(".quotes.parquet")
            for item in FILES
            if Path(item["file"]).parent.name == symbol
        )
        starts = []
        for path in files:
            if sha(path) != path.with_suffix(".sha256").read_text():
                raise ValueError("Invalid intermediate stream")
            starts.append(int(pd.read_parquet(path, columns=["ms"]).ms.iloc[0]))
        if len(starts) != 9 or not np.all(np.diff(starts) > 0):
            raise ValueError("Missing or unordered sessions")
        rows = []
        target = root / (symbol + ".parquet")
        with target.open("xb") as out:
            writer = None
            try:
                for i, (path, stop) in enumerate(zip(files, [*starts[1:], None], strict=True)):
                    df, counts = normalize(pd.read_parquet(path), stop)
                    df["session"] = i
                    table = pa.Table.from_pandas(df, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(out, table.schema)
                    writer.write_table(table)
                    rows.append(dict(file=path.name[:10], **counts))
            finally:
                if writer is not None:
                    writer.close()
        details[symbol] = dict(sessions=rows, data=sha(target))
        print(symbol, sum(r["rows"] for r in rows), flush=True)
    save(root / "datasets.json", dict(inputs=inputs(), data=details))


def freeze(root):
    meta = json.loads((root / "datasets.json").read_bytes())
    if meta["inputs"] != inputs():
        raise ValueError("Protocol changed")
    card = json.loads(CARD.read_bytes())
    locks = {}
    for s in SYMBOLS:
        job, data = root / s, root / (s + ".parquet")
        job.mkdir()
        if sha(data) != meta["data"][s]["data"]:
            raise ValueError("Input changed")
        choice = market.freeze(job, data, card["contract"], lambda *_: None, monotonic() + card["seconds"])
        locks[s] = save(job / "choice.json", choice)
        print(s, locks[s], flush=True)
    print(
        save(
            root / "manifest.json", dict(source=source(), datasets=sha(root / "datasets.json"), locks=locks)
        )
    )


def grade(root, expect):
    manifest = load(root / "manifest.json", expect)
    meta = load(root / "datasets.json", manifest["datasets"])
    if manifest["source"] != source() or meta["inputs"] != inputs() or sorted(manifest["locks"]) != SYMBOLS:
        raise ValueError("Protocol, code or cohort changed")
    card = json.loads(CARD.read_bytes())
    fixed = {}
    for s in SYMBOLS:
        job, data = root / s, root / (s + ".parquet")
        if sha(data) != meta["data"][s]["data"]:
            raise ValueError("Input changed")
        choice = load(job / "choice.json", manifest["locks"][s])
        replay = market.freeze(
            job, data, card["contract"], lambda *_: None, monotonic() + card["seconds"], replay=True
        )
        if choice != replay:
            raise ValueError("Refit changed")
        fixed[s] = choice
        print(s, "replayed", flush=True)
    audit = {
        s: market.grade(root / s, root / (s + ".parquet"), card["contract"], fixed[s]) for s in SYMBOLS
    }
    result = dict(protocol=expect, manifest=manifest, datasets=meta, choices=fixed, audit=audit)
    path = root / "results.json"
    if path.exists():
        if result != json.loads(path.read_bytes()):
            raise ValueError("Refusing to overwrite the previous audit")
    else:
        save(path, result)
    print(sha(path))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="stage", required=True)
    p = cmd.add_parser("prepare")
    p.add_argument("folder", type=Path)
    p.add_argument("root", type=Path)
    cmd.add_parser("freeze").add_argument("root", type=Path)
    g = cmd.add_parser("grade")
    g.add_argument("root", type=Path)
    g.add_argument("--expect", required=True)
    args = vars(cli.parse_args())
    {"prepare": prepare, "freeze": freeze, "grade": grade}[args.pop("stage")](**args)
