"""Lock a pair from NN5 selection errors, then study future misses and transfer."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

from ml_system.auto import interactions as m, seal


HERE = Path(__file__).parent
FILES = ("sources.json", "PROTOCOL.md", "study.py")
SOURCES = json.loads((HERE / "sources.json").read_bytes())


def versions():
    return dict(
        numpy=np.__version__,
        module=seal.sha(m.__file__),
        **{f: seal.sha(HERE / f) for f in FILES},
    )


def load(folder, key):
    meta = SOURCES[key]
    path = folder / meta["file"]
    if seal.sha(path) != meta["sha256"]:
        raise ValueError(f"Changed archive {key}")
    with zipfile.ZipFile(path) as z:
        (name,) = z.namelist()
        lines = z.read(name).decode("cp1252").splitlines()
    for line in lines[lines.index("@data") + 1 :]:
        if not line.strip() or line.startswith("#"):
            continue
        yield np.array(
            [
                float(v) if v != "?" else np.nan
                for v in line.rsplit(":", 1)[1].split(",")
            ]
        )


def forecasts(y, p):
    # Carry forward for forecasts only. Never fill feedback or evaluation labels.
    if not np.isfinite(y[0]):
        raise ValueError("Trim leading missing observations")
    filled = y[np.maximum.accumulate(np.where(np.isfinite(y), np.arange(len(y)), 0))]
    h = np.lib.stride_tricks.sliding_window_view(filled[:-1], 2 * p)
    ave = h[:, p:].mean(axis=1)
    return np.column_stack((h[:, -1], h[:, p], ave, 2 * ave - h[:, :p].mean(axis=1)))


def cases(folder, key, seen, omit, *, development=False):
    p = SOURCES[key]["period"]
    for i, raw in enumerate(load(folder, key)):
        if not np.isfinite(raw).any():
            omit["empty"] += 1
            continue
        y = raw[np.argmax(np.isfinite(raw)) :]
        n = len(y) - 2 * p
        cut, boundary = 3 * n // 5, 4 * n // 5
        # Dedupe on the visible prefix during search. Require the exact same
        # panel at replay before accepting results.
        identity = y[: 2 * p + boundary] if development else raw
        digest = hashlib.sha256(identity.astype("<f8").tobytes()).hexdigest()
        if digest in seen:
            if seen[digest] != key:
                raise ValueError("Duplicate trajectory across families")
            omit["duplicate"] += 1
            continue
        seen[digest] = key
        fit, stop = cut - p, boundary - p
        y0 = y[2 * p :]
        if np.isfinite(y0[p:cut]).sum() < 24 or np.isfinite(y0[cut:boundary]).sum() < 5:
            omit["short_prefix"] += 1
            continue
        if not development and np.isfinite(y0[boundary:]).sum() < 5:
            omit["short_test"] += 1
            continue
        y = y[: 2 * p + boundary] if development else y
        f = forecasts(y, p)
        target = y[2 * p :]
        if np.nanmean(np.square(target[p:cut] - f[p:cut].mean(axis=1))) == 0:
            omit["perfect"] += 1
            continue
        yield i, m.signals(f, target, p), target[p:], fit, stop


def lock(folder):
    t = time.process_time()
    totals = Counter()
    omit = Counter()
    records = []
    for i, x, y, fit, stop in cases(folder, "nn5", {}, omit, development=True):
        scores = m.search(x, y, fit, stop)
        totals.update(scores)
        records.append(i)
    ranks = sorted(totals, key=lambda pair: (-totals[pair], pair))
    return dict(
        version=versions(),
        selected=list(ranks[0]),
        development=records,
        omitted=dict(omit),
        scores=[dict(pair=list(k), gain=totals[k] / len(records)) for k in ranks],
        cpu=time.process_time() - t,
    )


BASES = ("mean", "stack", "direction", "state", "add", "reverse", "simple")


def digest(rows):
    a = {
        arm: np.array(
            [(r["mse"][arm] - r["mse"]["joint"]) / r["fit_mse"] for r in rows]
        )
        for arm in BASES
    }
    stats = {
        arm: dict(
            median=float(np.median(v)),
            mean=float(v.mean()),
            wins=int((v > 0).sum()),
            ties=int((v == 0).sum()),
            losses=int((v < 0).sum()),
        )
        for arm, v in a.items()
    }
    for regime in ("large", "rest"):
        kinds = Counter()
        for r in rows:
            kinds.update(r[regime]["by_error"])
        stats[regime] = dict(
            n=sum(kinds.values()),
            by_error=dict(kinds),
            normalized_gain_per_event=float(
                sum(r[regime]["gain_sum"] / r["fit_mse"] for r in rows)
                / sum(kinds.values())
            )
            if sum(kinds.values())
            else None,
        )
    return stats


def replay(folder, decision):
    if versions() != decision["version"]:
        raise ValueError("Input or code changed after registration")
    seen = {}
    panels = {}
    for key in SOURCES:
        t = time.process_time()
        rows = []
        omit = Counter()
        for i, x, y, fit, stop in cases(folder, key, seen, omit):
            run = m.panel(x, y, fit, decision["selected"])
            simple = m.choose_simple(m.loss(run, y, slice(fit, stop)))
            run["arms"]["simple"] = run["arms"][simple]
            record = m.diagnose(run, y, slice(stop, None))
            rows.append(
                dict(index=i, simple=simple, fit_end=fit, test_start=stop, **record)
            )
        if key == "nn5" and [r["index"] for r in rows] != decision["development"]:
            raise ValueError("Development and evaluation cohorts disagree")
        panels[key] = dict(
            summary=digest(rows),
            records=rows,
            omitted=dict(omit),
            cpu=time.process_time() - t,
        )
    return dict(
        panels=panels,
        meets_bar=all(
            v["summary"][base]["median"] > 0
            for k, v in panels.items()
            if k != "nn5"
            for base in ("add", "reverse", "direction", "state", "simple")
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("choice", type=Path)
    parser.add_argument("--expect")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.out:
            result = replay(args.folder, seal.load(args.choice, args.expect))
            print(seal.save(args.out, dict(choice=args.expect, **result)))
        else:
            print(seal.save(args.choice, lock(args.folder)))


if __name__ == "__main__":
    main()
