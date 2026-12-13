"""C110. Collect bounded public metadata and static graphs, without executing notebook code."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

from . import notebook_snapshot as snapshot
from .notebook_build import row_for
from .notebook_pack import rows, encode

HERE = Path(__file__).parent
PREFERRED = re.compile(r"market-prediction|market-data|optiver|crypto|ubiquant|volatility|stock-|forecast|demand|time-series|store-sales|m5-|order-book|financial")


def picks():
    seen = set()
    queue = []
    for r in rows(HERE / "notebooks-c84-selection.jsonl.gz"):
        if r.pop("status") != "pending":
            continue
        topics = set(r["contests"])
        queue.append((not bool(PREFERRED.search(" ".join(topics))), not bool(topics - seen), len(queue), r))
        seen.update(topics)
    return [r for *_, r in sorted(queue)[:1000]]


def collect(cache):
    cache.mkdir(parents=True, exist_ok=True)
    # Do not retry failed requests from the earlier wave during the second wave.
    log = cache / "status.jsonl"
    seen = {json.loads(line)[0] for line in log.read_text().splitlines()} if log.exists() else set()
    snapshot.download([r for r in picks() if r["version"] not in seen], cache)


def export(cache, path):
    from ml_system.campaign.notebooks import Catalog
    base = Catalog()
    known = set(base.ids)
    failed = dict(json.loads(line) for line in (cache / "status.jsonl").read_text().splitlines())
    counts = Counter()
    result = []
    for pick in picks():
        row = row_for(pick, cache, failed)
        if row["status"] == "analyzed":
            key = row["code_sha256"][:16]
            if key in known:
                row["status"] = "duplicate"
            else:
                known.add(key)
            row["id"] = key
            if row["status"] == "duplicate":
                del row["steps"], row["edges"]
        counts[row["status"]] += 1
        result.append(row)
    path.write_bytes(gzip.compress(b"".join(encode(r)+b"\n" for r in result), mtime=0))
    analyzed = [r for r in result if r["status"] == "analyzed"]
    summary = dict(sha256=sha256(path.read_bytes()).hexdigest(), statuses=dict(counts),
                   contests=len({tag for r in analyzed for tag in r["contests"]}),
                   versions=len(result), edges=sum(len(r["edges"]) for r in analyzed),
                   graphs=sum(bool(r["edges"]) for r in analyzed), calls=sum(len(r["steps"]) for r in analyzed),
                   author_rank_pairs=len({tuple(sorted(r["ranks"].items())) for r in analyzed}))
    path.with_suffix("").with_suffix(".json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, help="Build from an existing download cache without fetching")
    args = parser.parse_args()
    if args.out:
        export(args.cache, args.out)
    else:
        collect(args.cache)
