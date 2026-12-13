"""Read the independent public archive in memory without unpacking or running files."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from hashlib import sha1, sha256
from io import StringIO
import json
from pathlib import Path, PurePosixPath
import re
import tarfile

from ml_system.campaign.harvest import RESTRICTED
from ml_system.campaign.techniques import LIMIT

from .notebook_build import analyze

REV = "d45eb220eb6a28da69b4781fbc18945e2cb47e21"
PREFIX = f"Data-Science-Pipeline-Detector-{REV}/dataset/"
REPO = "sajedjalil/Data-Science-Pipeline-Detector"


def metadata(raw):
    refs = defaultdict(set)
    for r in csv.DictReader(StringIO(raw.decode("utf-8-sig", errors="replace"))):
        ref = r.get("ref", "")
        if re.fullmatch(r"[a-zA-Z0-9_-]+/[\w.-]+", ref) and r.get("isPrivate") == "False":
            refs[(r["author"], ref.split("/")[1])].add(ref)
    return refs


def scan(archive, counts):
    # Git sorts filenames and author directories together. A table can follow its notebooks.
    tables = {}
    with tarfile.open(archive, mode="r|gz", bufsize=1 << 20) as tar:
        for member in tar:
            if not member.isfile() or not member.name.startswith(PREFIX):
                continue
            path = PurePosixPath(member.name.removeprefix(PREFIX))
            if path.suffix == ".csv" and len(path.parts) == 2 and member.size < 8 << 20:
                tables[path.parts[0]] = metadata(tar.extractfile(member).read())
    with tarfile.open(archive, mode="r|gz", bufsize=1 << 20) as tar:
        for member in tar:
            if not member.isfile() or not member.name.startswith(PREFIX):
                continue
            path = PurePosixPath(member.name.removeprefix(PREFIX))
            if len(path.parts) < 2:
                continue
            contest = path.parts[0]
            if path.suffix not in (".ipynb", ".py"):
                continue
            counts["files"] += 1
            if RESTRICTED.search(str(path)) or not re.fullmatch(r"[\w.-]+", contest):
                counts["scope"] += 1
                continue
            if member.size > LIMIT:
                counts["size"] += 1
                continue
            raw = tar.extractfile(member).read()
            refs = tables.get(contest, {}).get((path.parent.name, path.stem), set())
            ref = next(iter(refs)) if len(refs) == 1 else None
            yield contest, ref, raw


def describe(args):
    contest, ref, raw = args
    header = dict(contests=[contest], ref=ref, sha256=sha256(raw).hexdigest(),
                  blob=sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest())
    try:
        return {**header, **analyze(raw)}
    except (ValueError, KeyError, TypeError, RecursionError, AttributeError, IndexError, OverflowError) as e:
        return dict(**header, status="unsupported-" + type(e).__name__)


def process(archive, out, workers):
    counts = Counter()
    seen = {}
    source = scan(archive, counts)
    with ProcessPoolExecutor(max_workers=workers) as pool, gzip.open(out, "wt", compresslevel=2) as stream:
        while True:
            batch = []
            size = 0
            for entry in source:
                batch.append(entry)
                size += len(entry[2])
                if size > 36 << 20 or len(batch) == 500:
                    break
            if not batch:
                break
            for row in pool.map(describe, batch, chunksize=4):
                counts[row["status"]] += 1
                if row["status"] == "analyzed":
                    same = seen.setdefault(row["code_sha256"], row["sha256"])
                    if same != row["sha256"]:
                        row.pop("steps")
                        row.pop("edges")
                        row["status"] = "duplicate"
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            if counts["files"] // 2000 != (counts["files"] - len(batch)) // 2000:
                print(counts["files"], len(seen), flush=True)
    out.with_suffix(".counts").write_text(json.dumps(counts, sort_keys=True))
    print(counts, len(seen))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    process(args.archive, args.output, args.workers)
