"""Exploratory leave-one-model-out comparisons, only after exact replay of all original predictions."""

import argparse
import json
from pathlib import Path
import numpy as np
from ml_system.auto.seal import save, sha
from .audit import panel


def analyze(root, cases, original):
    results = {}
    for task, name in cases.items():
        folds = []
        for i in range(10):
            entry = original["folds"][f"{task}/{i}"]
            (folder,) = root.glob(f"*/predictions/{name}/{i}")
            path = folder / "predictions.locked.npz"
            held = folder / "predictions.held.npy"
            if sha(path) != entry["locked"] or sha(held) != entry["held"]:
                raise ValueError(f"{name} fold {i} does not match the first run")
            y = np.load(held, allow_pickle=False)
            with (
                np.load(path, allow_pickle=False) as data,
                np.load(
                    folder / "predictions.ablation.npz", allow_pickle=False
                ) as drops,
            ):
                p = data["models"][np.arange(len(y)), y]
                inner = data["loss"]
                values = {}
                for j in range(3):
                    w = drops[f"drop_{j}"]
                    if w[j] != 0 or abs(w.sum() - 1) > 1e-10 or w.min() < 0:
                        raise ValueError("Invalid reduced weights")
                    values[f"drop_{j}"] = float(-np.log(p @ w).mean())
                full = p @ data["weights"]
                single = p[:, inner.argmin()]
                worst = int(inner.argmax())
                tail = single < 0.05
                folds.append(
                    dict(
                        **values,
                        worst=worst,
                        drop_worst=values[f"drop_{worst}"],
                        full=entry["loss"]["stack"],
                        worst_weight=float(data["weights"][worst]),
                        tail=int(tail.sum()),
                        single_sum=float(single[tail].sum()),
                        stack_sum=float(full[tail].sum()),
                    )
                )
        n = sum(r["tail"] for r in folds)
        results[name] = dict(
            means={
                k: float(np.mean([r[k] for r in folds]))
                for k in (
                    "full",
                    "drop_worst",
                    "drop_0",
                    "drop_1",
                    "drop_2",
                    "worst_weight",
                )
            },
            tail_rows=n,
            tail_means={
                k: sum(r[k + "_sum"] for r in folds) / n if n else None
                for k in ("single", "stack")
            },
            folds=folds,
        )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("small", type=Path)
    cli.add_argument("large", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    base = json.loads(a.report.read_bytes())
    print(
        save(
            a.out,
            dict(
                source=sha(a.report),
                increment=analyze(a.small, panel(), base["increment"]),
                transfer=analyze(a.large, panel(3), base["transfer"]),
            ),
        )
    )
