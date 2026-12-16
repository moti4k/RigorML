"""Which related terms would the larger library have returned without the target collections?"""

from collections import Counter
import json
from pathlib import Path
from time import process_time, monotonic
from ml_system.auto import frontier as f

HERE = Path(__file__).parent
TARGETS = ("300", "306", "336", "340")
ARMS = ("core", "wide", "fused")


def digest(key):
    return f.sha256(key.encode()).digest()


def benchmark(core, full):
    targets = {v: {} for v in TARGETS}
    train = {}
    for key, tokens in full.items():
        volume = key.split("/")[0][1:]
        if volume in targets:
            targets[volume][key] = tokens
        else:
            train[key] = tokens
    if not set(core) <= set(train):
        raise ValueError("A target volume was in the old index")
    return f.Frontier(core), f.Frontier(train), targets


def query(key, tokens, old):
    words = frozenset(tokens)
    valid = [t for t in sorted(words) if len(old.postings.get(t, ())) >= 5]
    if len(valid) < 3:
        return None
    masked = min(valid, key=lambda x: digest(key + "/" + x))
    return words - {masked}, masked


def one(key, tokens, old, wide, measure):
    item = query(key, tokens, old)
    if item is None:
        return None
    visible, hidden = item
    lists = {}
    for name, bank in zip(ARMS, (old, wide)):
        start = process_time()
        ranking = bank.rank(visible, hide=set(tokens))
        lists[name] = bank.suggest(ranking, visible)
        measure[name] += process_time() - start
    start = process_time()
    lists["fused"] = f.fuse(lists["core"], lists["wide"])
    measure["fused"] += process_time() - start
    return {
        name: values.index(hidden) + 1 if hidden in values[:10] else 0
        for name, values in lists.items()
    }


def summarize(rows):
    if not rows:
        raise ValueError("No eligible titles")
    out = {}
    for arm in ARMS:
        positions = [r[arm] for r in rows.values()]
        diffs = [int(bool(r[arm])) - int(bool(r["core"])) for r in rows.values()]
        hits = sum(bool(x) for x in positions)
        out[arm] = dict(
            hits=hits,
            rate=hits / len(rows),
            mrr=sum(1 / x for x in positions if x) / len(rows),
            wins=diffs.count(1),
            losses=diffs.count(-1),
            ties=diffs.count(0),
        )
    return out


def rule(by_volume):
    out = {}
    for arm in ARMS[1:]:
        deltas = [
            v["scores"][arm]["rate"] - v["scores"]["core"]["rate"]
            for v in by_volume.values()
        ]
        out[arm] = dict(
            volumes_up=sum(x > 0 for x in deltas),
            worst=min(deltas),
            qualifies_for_another_test=sum(x > 0 for x in deltas) >= 3
            and min(deltas) >= -0.01,
        )
    return out


def main():
    wall = monotonic()
    cpu = process_time()
    core = json.loads(f.INDEX.read_bytes())
    expanded = f.combined(core, json.loads(f.SUPPLEMENT.read_bytes()))
    a, b, tests = benchmark(core["records"], expanded["records"])
    times = Counter()
    records = {}
    for vol, part in tests.items():
        rows = {}
        keys = sorted(part, key=digest)[:300]
        for k in keys:
            if process_time() - cpu > 600:
                raise TimeoutError("Study time limit reached")
            rr = one(k, part[k], a, b, times)
            if rr is not None:
                rows[k] = rr
        records[vol] = dict(
            population=len(part),
            sample=len(keys),
            eligible=len(rows),
            scores=summarize(rows),
            ranks=rows,
        )
    return dict(
        plan=f.seal.sha(HERE / "PLAN.md"),
        core=f.seal.sha(f.INDEX),
        extra=f.seal.sha(f.SUPPLEMENT),
        engine=f.seal.sha(f.__file__),
        old=len(a.rows),
        wide=len(b.rows),
        decision=rule(records),
        volumes=records,
        seconds=dict(
            cpu=process_time() - cpu, wall=monotonic() - wall, queries=dict(times)
        ),
    )


if __name__ == "__main__":
    print(f.seal.encode(main()).decode().strip())
