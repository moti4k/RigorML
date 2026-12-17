"""Factorial replay of two sampling decisions on held query panels."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from ml_system.literature import retrieve
from benchmarks.system.auto.literature.replay import read


def mirror(rng, ordered):
    """Fixed size and equal inclusion even with an unpaired center."""
    n = len(ordered)
    low = rng.choice(n // 2, size=12, replace=False)
    positions = np.r_[low, n - 1 - low]
    if n % 2 and rng.random() < 24 / n:
        positions[rng.integers(24)] = n // 2
    return ordered[positions]


def assess(values, overlap, ids, repeats=1000):
    """Simulate annotation on development queries. Keep audit judgments out of sampling."""
    order = sorted(range(len(ids)), key=lambda i: sha256(ids[i].encode()).digest())
    cut = 2 * len(order) // 3
    if (
        cut < 24
        or len(set(ids)) != len(ids)
        or len(values) != len(ids)
        or len(overlap) != len(ids)
    ):
        raise ValueError("Require aligned values for at least 36 distinct queries")
    dev = np.array(order[:cut])
    reference = values[dev].mean(axis=0)
    strata = np.array_split(sorted(dev, key=lambda i: overlap[i]), 4)
    rng = np.random.default_rng(7716)
    pairs = list(combinations(range(values.shape[1]), 2))
    choices = {}
    summary = {}
    for name, blocks, paired in [
        ("independent", [dev], False),
        ("paired", [dev], True),
        ("stratified", strata, False),
        ("both", strata, True),
        ("mirror", [np.concatenate(strata)], True),
    ]:
        estimates = []
        cost = []
        for _ in range(repeats):
            estimate = np.zeros(values.shape[1])
            selected = set()
            for group in blocks:
                draw = None
                for j in range(values.shape[1]):
                    if draw is None or not paired:
                        draw = (
                            mirror(rng, group)
                            if name == "mirror"
                            else rng.choice(
                                group, size=24 // len(blocks), replace=False
                            )
                        )
                        selected.update(draw)
                    estimate[j] += len(group) / len(dev) * values[draw, j].mean()
            estimates.append(estimate)
            cost.append(len(selected))
        choices[name] = np.argmax(estimates, axis=1)
        err = np.array(estimates) - reference
        summary[name] = dict(
            gap_mse=float(np.mean([(err[:, i] - err[:, j]) ** 2 for i, j in pairs])),
            mean_distinct_queries=float(np.mean(cost)),
            choices=np.bincount(choices[name], minlength=values.shape[1]).tolist(),
        )
    # No held values touched above.
    audit = values[order[cut:]].mean(axis=0)
    for name, ix in choices.items():
        summary[name]["held_regret"] = float(np.mean(audit.max() - audit[ix]))
    return dict(
        development=cut,
        audit=len(order) - cut,
        repeats=repeats,
        held_means=audit.tolist(),
        designs=summary,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("vectors", type=Path)
    args = parser.parse_args()
    ids, titles, texts, qs, gold = read(args.archive)
    with np.load(args.vectors, allow_pickle=False) as v:
        if v["archive"].item() != sha256(args.archive.read_bytes()).hexdigest():
            raise ValueError("Wrong archive")
        paths, _ = retrieve(
            titles, texts, [q["text"] for q in qs], vectors=(v["docs"], v["queries"])
        )
    discount = 1 / np.log2(2 + np.arange(10))
    overlap = []
    values = []
    for i, query in enumerate(qs):
        overlap.append(len(set(paths["words"][i][:10]) & set(paths["dense"][i][:10])))
        targets = gold[query["_id"]]
        values.append(
            [
                sum(
                    weight for j, weight in zip(order[i], discount) if ids[j] in targets
                )
                / discount[: len(targets)].sum()
                for order in paths.values()
            ]
        )
    print(
        json.dumps(
            dict(
                routes=list(paths),
                **assess(np.array(values), overlap, [q["_id"] for q in qs])
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
