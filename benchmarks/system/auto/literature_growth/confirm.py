"""Re-run the same hidden-term test on wholly absent volumes."""

from collections import Counter
import json
from pathlib import Path
import sys
from time import process_time
from . import study, build
from ml_system.auto import frontier as f

VOLUMES = ("172", "195", "209", "211", "213", "216", "219", "222")


def assess(records):
    scores = {}
    for arm in study.ARMS:
        ranks = [
            r[arm] for result in records.values() for r in result["ranks"].values()
        ]
        scores[arm] = dict(
            hits=sum(bool(v) for v in ranks),
            mrr=sum(1 / x for x in ranks if x) / len(ranks),
            n=len(ranks),
        )
    delta = [
        v["scores"]["fused"]["rate"] - v["scores"]["core"]["rate"]
        for v in records.values()
    ]
    up = sum(x > 0 for x in delta)
    down = sum(x < 0 for x in delta)
    gate = (
        len(records) >= 7
        and up > down
        and min(delta) >= -0.01
        and scores["fused"]["hits"] > scores["core"]["hits"]
        and scores["fused"]["mrr"] >= scores["core"]["mrr"]
    )
    return dict(
        pooled=scores,
        up=up,
        down=down,
        ties=len(delta) - up - down,
        worst=min(delta),
        passed=gate,
    )


def main(folder):
    folder.mkdir(exist_ok=True, parents=True)
    spec = json.loads((study.HERE / "independent.json").read_bytes())
    core = json.loads(f.INDEX.read_bytes())
    wide = f.combined(core, json.loads(f.SUPPLEMENT.read_bytes()))
    if set(VOLUMES) & set(wide["volumes"]) or set(VOLUMES) != set(spec):
        raise ValueError("Invalid reference bank")
    old, big = [f.Frontier(x["records"]) for x in [core, wide]]
    totals = Counter()
    records = {}
    elapsed = 0
    for v in VOLUMES:
        path = build.read(folder, v, spec[v])
        start = process_time()
        part = f.volume(v, path.read_bytes())["records"]
        sample = sorted(part, key=study.digest)[:300]
        rows = {}
        for k in sample:
            value = study.one(k, part[k], old, big, totals)
            if value is not None:
                rows[k] = value
            if elapsed + process_time() - start > 600:
                raise TimeoutError("Confirmation limit")
        records[v] = dict(
            population=len(part),
            sample=len(sample),
            eligible=len(rows),
            scores=study.summarize(rows),
            ranks=rows,
        )
        elapsed += process_time() - start
    return dict(
        plan=f.seal.sha(study.HERE / "CONFIRM.md"),
        core=f.seal.sha(f.INDEX),
        extra=f.seal.sha(f.SUPPLEMENT),
        reference=f.seal.sha(study.HERE / "independent.json"),
        algorithm=f.seal.sha(study.__file__),
        decision=assess(records),
        volumes=records,
        seconds=dict(cpu=elapsed, queries=dict(totals)),
    )


if __name__ == "__main__":
    print(f.seal.encode(main(Path(sys.argv[1]))).decode().strip())
