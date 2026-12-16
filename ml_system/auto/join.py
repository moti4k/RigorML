"""Join a continuous tape or a pinned list of independently covered sessions."""

from contextlib import closing
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from . import book, trade_stream
from .seal import load, save, sha


def _sources(depth, tape, lag_ms, start_ms, stop_ms, manifest_sha256):
    sessions = book.sessions(depth)
    if manifest_sha256 is None:
        if start_ms is None or stop_ms is None:
            raise ValueError("Provide both coverage bounds or --manifest-sha256")
        yield (
            sessions,
            tape,
            dict(lag_ms=lag_ms, start_ms=start_ms, stop_ms=stop_ms),
            None,
        )
        return
    if start_ms is not None or stop_ms is not None:
        raise ValueError("Use only per-session coverage with a manifest")
    records = load(tape, manifest_sha256)
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty list of tape sessions")
    previous = None
    for part, item in zip(sessions, records, strict=True):
        if not isinstance(item, dict) or set(item) != {
            "session",
            "file",
            "sha256",
            "start_ms",
            "stop_ms",
        }:
            raise ValueError("Invalid tape session fields")
        if item["session"] != str(part.session.iloc[0]):
            raise ValueError("Manifest session differs from book")
        start, stop = item["start_ms"], item["stop_ms"]
        if (
            type(start) is not int
            or type(stop) is not int
            or (previous is not None and start < previous)
        ):
            raise ValueError("Use separate, ordered coverage intervals")
        previous = stop
        name = item["file"]
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            raise ValueError("Expected relative trade path")
        root = tape.resolve().parent
        path = (root / name).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or sha(path) != item["sha256"]
        ):
            raise ValueError("Check local tape file and digest")
        yield (
            (part,),
            path,
            dict(lag_ms=lag_ms, start_ms=start, stop_ms=stop),
            item["sha256"],
        )


def _attach(sessions, path, config, digest, stats, writer):
    count = 0

    def counted():
        nonlocal count
        with closing(trade_stream.batches(path)) as batches:
            for batch in batches:
                count += len(batch)
                yield batch

    with closing(counted()) as batches:
        for part in trade_stream.align(sessions, batches, **config):
            info = dict(rows=len(part), nonzero=int(part.signed_volume.ne(0).sum()))
            if digest is not None:
                info.update(tape=digest, coverage=config)
            stats.append(info)
            writer(part)
    if digest is not None:
        if sha(path) != digest:
            raise ValueError("Trade file changed during join")
        stats[-1]["tape_rows"] = count
    return count


def join(
    depth, tape, output, *, lag_ms, start_ms=None, stop_ms=None, manifest_sha256=None
):
    output, tape = Path(output), Path(tape)
    receipt = output.with_suffix(output.suffix + ".join.json")
    if output.suffix != ".parquet" or output.exists() or receipt.exists():
        raise ValueError(
            "Choose a new .parquet destination and keep the .join.json receipt"
        )
    cfg = dict(lag_ms=lag_ms, start_ms=start_ms, stop_ms=stop_ms)
    if manifest_sha256 is not None:
        cfg = dict(lag_ms=lag_ms, manifest_sha256=manifest_sha256)
    inputs = dict(
        book=sha(depth),
        tape=sha(tape),
        join=sha(__file__),
        clock=sha(trade_stream.__file__),
        sessions=sha(book.__file__),
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    stats = []
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "joined.parquet"
        writer = None

        def write(part):
            nonlocal writer
            table = pa.Table.from_pandas(part, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema)
            writer.write_table(table)

        rows = 0
        try:
            for sessions, file, config, digest in _sources(
                depth, tape, lag_ms, start_ms, stop_ms, manifest_sha256
            ):
                rows += _attach(sessions, file, config, digest, stats, write)
        finally:
            if writer is not None:
                writer.close()
        if not stats or inputs["book"] != sha(depth) or inputs["tape"] != sha(tape):
            raise ValueError("Missing or changed input")
        result = dict(
            inputs=inputs,
            coverage=cfg,
            sessions=stats,
            tape_rows=rows,
            output=sha(path),
        )
        with path.open("rb") as src, output.open("xb") as dst:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(chunk)
        return save(receipt, result)
