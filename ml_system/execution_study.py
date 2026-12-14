"""Historical sensitivity study. Local files only. No account, order or venue interfaces."""
from collections import Counter
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import passive


def available_at(grid, events, received, values, *, latency_ms, stale_ms):
    """As-of alignment for a second venue or chain. Respect finality, feed delay and observed arrival."""
    grid, events, received, values = (np.asarray(v, dtype=float) for v in (grid, events, received, values))
    if (any(v.ndim != 1 or not np.isfinite(v).all() for v in (grid, events, received, values)) or
            not len(events) == len(received) == len(values) or not np.isfinite([latency_ms, stale_ms]).all()
            or latency_ms < 0 or stale_ms < 0):
        raise ValueError("Invalid source clocks")
    available = np.maximum(events+latency_ms, received)
    order = np.argsort(available, kind="stable")
    # A late older snapshot must not overwrite an already available fresher snapshot.
    best, snapshots = None, []
    for i in order:
        if best is None or events[i] >= events[best]:
            best = i
        snapshots.append(best)
    positions = np.searchsorted(available[order], grid, side="left")-1
    out = np.full(len(grid), np.nan)
    valid = np.flatnonzero(positions >= 0)
    idx = np.array(snapshots, dtype=int)[positions[valid]]
    out[valid] = np.where(grid[valid]-events[idx] <= stale_ms, values[idx], np.nan)
    return out


def stress(train, held, cost):
    grade = passive.compare(train, held)
    x, y, _ = zip(*train)
    z, target, mark = zip(*held)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.25, max_iter=500)).fit(x, y)
    # A fixed quantile learned on earlier observations, with no markout selection.
    cut = float(np.quantile(model.predict_proba(x)[:, 1], .75))
    prob = model.predict_proba(z)[:, 1]
    result = {}
    slices = dict(all=np.ones(len(held), bool), high_proxy=prob >= cut, low_proxy=prob < cut,
                  tight=np.array([v[1] for v in z]) <= .0100001, wide=np.array([v[1] for v in z]) > .0100001)
    for name, mask in slices.items():
        obs = [m for m, take in zip(mark, mask) if take and m is not None]
        count = int(mask.sum())
        events = int(np.sum(np.asarray(target)[mask]))
        result[name] = dict(opportunities=count, proxy_events=events, marks=len(obs),
                            negative_marks=sum(m < 0 for m in obs), missing_marks=events-len(obs),
                            mean_move=float(np.mean(obs)) if obs else None,
                            mean_move_minus_assumed_cost=float(np.mean(obs))-cost if obs else None)
    return dict(calibration=grade, training_cut=cut, conditional=result)


def replay(folder, manifest, cost=.001):
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("Use a nonnegative hypothetical one-unit cost")
    rows = json.loads(manifest.read_text())["markets"]
    tape = {}
    seen = set()
    for item in sorted(rows, key=lambda x: x["path"]):
        p = folder / Path(item["path"]).name
        start = int(p.stem.split("-")[-1])*1000
        if start in seen or sha256(p.read_bytes()).hexdigest() != item["sha"]:
            raise ValueError("Market changed or duplicate start")
        seen.add(start)
        with ZipFile(p) as z:
            if len(z.infolist()) != 1 or z.infolist()[0].file_size > 512*1024**2:
                raise ValueError("Check archive")
            with z.open(z.namelist()[0]) as stream:
                quotes, prints, late = passive.records(stream, start)
        day = int(item["path"].split("/")[3])
        wave = int(day >= 24)
        for delay in (250, 550):
            for factor in (.5, 1., 1.5):
                for horizon in (250, 1000):
                    label = f"{delay}/{factor}/{horizon}"
                    data = tape.setdefault(label, dict(counts=[Counter(), Counter()], windows=[[], []], data=[[], []]))
                    counts, probes = passive.probe(quotes, prints, start, delay, queue_factor=factor, horizon_ms=horizon)
                    data["windows"][wave].append(start)
                    data["counts"][wave].update(counts)
                    data["counts"][wave].update(files=1, late=late)
                    data["data"][wave].extend(probes)
    for record in tape.values():
        early, late = record.pop("windows")
        if max(early)+300000 > min(late):
            raise ValueError("Overlapping train and evaluation windows")
        record.update(stress(*record.pop("data"), cost))
    return dict(schema="superml.execution/1", scope="equal-price sell volume proxy conditioned on book coverage",
                markets=len(seen), assumed_cost=cost, manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                keys=["latency_ms", "displayed_queue_factor", "mark_horizon_ms"], settings=tape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cost", type=float, default=.001)
    a = parser.parse_args()
    data = replay(a.folder, a.manifest, a.cost)
    with a.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
