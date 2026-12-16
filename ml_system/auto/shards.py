"""Resumable map over independent files. Reducers see only complete, verified outputs."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import os
import shutil
import tempfile
import time

from .seal import encode, sha


@dataclass(frozen=True)
class Part:
    key: str
    file: Path
    reused: bool
    receipt: dict


def _check(part, identity):
    path = part / "result"
    stamp = part / "receipt.json"
    if part.is_symlink() or path.is_symlink() or stamp.is_symlink():
        raise ValueError("Unexpected link in shard cache")
    receipt = json.loads(stamp.read_bytes())
    if receipt["identity"] != identity or sha(path) != receipt["output_sha256"]:
        raise ValueError(
            f"Shard cache mismatch for {identity['key']}. Isolate the damaged part before restarting."
        )
    return path, receipt


def map_files(files, directory, transform, *, recipe, reserve_bytes=0):
    """Yield one Part per key, in sorted order. Use a private, trusted cache.

    transform(input_path, output_path) must write one regular file and return
    JSON statistics. Include code, settings and dependencies in recipe. No
    mutable shared state or training across shards. Keep the reducer separate.
    """
    if not files or not isinstance(recipe, dict) or not recipe:
        raise ValueError("Provide inputs and an explicit recipe")
    if type(reserve_bytes) is not int or reserve_bytes < 0:
        raise ValueError("Expected a nonnegative disk reserve")
    if any(not isinstance(key, str) or not key.strip() for key in files):
        raise ValueError("Use stable nonempty string keys")
    digest = sha256(encode(recipe)).hexdigest()
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    inputs = {k: Path(p).resolve(strict=True) for k, p in files.items()}
    seen = set()
    for path in inputs.values():
        stat = path.stat()
        inode = (stat.st_dev, stat.st_ino)
        if not path.is_file() or inode in seen:
            raise ValueError("Use distinct regular input files")
        seen.add(inode)

    for key in sorted(inputs):
        source = inputs[key]
        identity = dict(
            schema=1, key=key, recipe_sha256=digest, input_sha256=sha(source)
        )
        part = directory / sha256(encode(identity)).hexdigest()
        reused = part.exists()
        if not reused:
            if shutil.disk_usage(directory).free <= reserve_bytes:
                raise OSError("Shard disk reserve reached")
            start = time.monotonic()
            temp = Path(tempfile.mkdtemp(dir=directory, prefix=".pending-"))
            try:
                output = temp / "result"
                stats = transform(source, output)
                if (
                    not isinstance(stats, dict)
                    or output.is_symlink()
                    or not output.is_file()
                ):
                    raise ValueError(
                        "Return statistics and write a regular output file"
                    )
                if sha(source) != identity["input_sha256"]:
                    raise ValueError("Input changed during processing")
                if shutil.disk_usage(directory).free < reserve_bytes:
                    raise OSError("Shard disk reserve reached")
                receipt = dict(
                    identity=identity,
                    stats=stats,
                    input_bytes=source.stat().st_size,
                    output_bytes=output.stat().st_size,
                    output_sha256=sha(output),
                    seconds=time.monotonic() - start,
                )
                (temp / "receipt.json").write_bytes(encode(receipt))
                os.rename(temp, part)
            finally:
                if temp.exists():
                    shutil.rmtree(temp)
        path, receipt = _check(part, identity)
        yield Part(key, path, reused, receipt)
