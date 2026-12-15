"""Attach a single local trade tape to a prepared depth file. Save provenance separately."""

from pathlib import Path
import tempfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import book, trades
from .seal import save, sha


def join(depth, tape, output, *, lag_ms, start_ms, stop_ms):
    output = Path(output)
    receipt = output.with_suffix(output.suffix + ".join.json")
    if output.suffix != ".parquet" or output.exists() or receipt.exists():
        raise ValueError("Choose a new .parquet destination and keep the .join.json receipt")
    cfg = dict(lag_ms=lag_ms, start_ms=start_ms, stop_ms=stop_ms)
    inputs = dict(
        book=sha(depth), tape=sha(tape), join=sha(Path(__file__)), clock=sha(Path(trades.__file__))
    )
    frame = pd.read_parquet(tape) if Path(tape).suffix == ".parquet" else pd.read_csv(tape)
    if not {"quantity", "transact_time", "is_buyer_maker"} <= set(frame):
        raise ValueError("Supply the transaction timestamp, size and boolean buyer maker flag")
    output.parent.mkdir(exist_ok=True, parents=True)
    stats = []
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "joined.parquet"
        writer = None
        try:
            for part in book.sessions(depth):
                part["signed_volume"] = trades.incremental(part, frame, **cfg)
                stats.append(dict(rows=len(part), nonzero=int(part.signed_volume.ne(0).sum())))
                table = pa.Table.from_pandas(part, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(path, table.schema)
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        if not stats or inputs["book"] != sha(depth) or inputs["tape"] != sha(tape):
            raise ValueError("Missing or changed input")
        result = dict(inputs=inputs, coverage=cfg, sessions=stats, tape_rows=len(frame), output=sha(path))
        # Never overwrite an existing destination, even if a concurrent run created it.
        with path.open("rb") as src, output.open("xb") as dst:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(chunk)
        return save(receipt, result)
