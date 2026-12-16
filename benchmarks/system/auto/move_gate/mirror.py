"""Fit trusted custom forecasts, replay them and grade decisions on the original clocks."""

import json
from pathlib import Path
import sys
from time import monotonic
import numpy as np
from sklearn.linear_model import Ridge
from ml_system.auto import market, seal
from .review import CARD, HERE


def design(row, reflection=1):
    q, d, f = row["queue"], row["depth"], row["flow"]
    v = [
        q,
        d,
        f,
        row["previous"],
        row["momentum"],
        row["pressure"],
        q**3,
        d**3,
        q * d * q,
        d * q * d,
        q * d * f,
        (q - d) ** 2 * f,
    ]
    return np.array([reflection * x for x in v] + [row["spread"], row["age"]])


def factory(component):
    if component not in {"raw", "odd", "even"}:
        raise ValueError(component)

    def fit(x, y, seed):
        a = np.stack([design(row) for row in x.to_dict("records")])
        scale = np.maximum(1e-12, a.std(axis=0))
        model = Ridge(alpha=10).fit(a / scale, y)
        slope = model.coef_ / scale

        def predict(row):
            raw = model.intercept_ + design(row) @ slope
            if component == "raw":
                return raw
            opposite = model.intercept_ + design(row, -1) @ slope
            return (raw - opposite) / 2 if component == "odd" else (raw + opposite) / 2

        return predict

    return fit


def run(data, root):
    root.mkdir(exist_ok=False, parents=True, mode=0o700)
    cfg = json.loads(CARD.read_bytes())["contract"]
    custom = {k: factory(k) for k in ("raw", "odd", "even")}
    options = dict(names=["flow", *custom], custom=custom)

    def pins():
        return dict(
            data=seal.sha(data),
            code=seal.sha(__file__),
            engine=seal.source(),
            plan=seal.sha(HERE / "MIRROR.md"),
            config=seal.sha(CARD),
        )

    locked = pins()

    def solve(replay):
        return market.freeze(
            root,
            data,
            cfg,
            lambda *_: None,
            monotonic() + 300,
            replay=replay,
            **options,
        )

    first = solve(False)
    ticket = seal.save(
        root / "before.json",
        dict(inputs=locked, choice=first, actions=seal.sha(root / "actions.npz")),
    )
    verified = solve(True)
    if (
        locked != pins()
        or first != verified
        or seal.load(root / "before.json", ticket)["actions"]
        != seal.sha(root / "actions.npz")
    ):
        raise ValueError("Replication failed")
    names = verified["method_order"]
    changes = []
    with np.load(root / "actions.npz", allow_pickle=False) as archive:
        for i in range(5, 9):
            actions = archive[f"side{i}"]
            changes.append(
                int(
                    np.count_nonzero(
                        actions[names.index("odd")] != actions[names.index("raw")]
                    )
                )
            )
    audit = market.grade(root, data, cfg, verified)
    if locked != pins():
        raise ValueError("Source changed during audit")
    wins = sum(
        r["scores"]["odd"]["net_bps"] > max(0, r["scores"]["raw"]["net_bps"])
        for r in audit["sessions"]
    )
    return dict(
        ticket=ticket,
        selected=verified["selected"],
        changes=changes,
        audit=audit,
        wins=wins,
        passes=wins >= 3,
    )


if __name__ == "__main__":
    print(seal.encode(run(*map(Path, sys.argv[1:]))).decode().strip())
