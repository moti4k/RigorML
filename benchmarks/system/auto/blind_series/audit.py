"""Reconcile series ids, variable horizons and the original sealed predictions."""

import argparse
import json
from pathlib import Path
import numpy as np
from ml_system.auto import seal, panel_forecast as estimator
from . import data

HERE = Path(__file__).parent
REFERENCE = {
    "THETA": 12.76,
    "ForecastPro": 13.06,
    "ForcX": 13.09,
    "B-J auto": 13.72,
    "AutoBox2": 13.82,
    "AutoBox1": 15.20,
    "AutoBox3": 15.46,
}
ARCHIVE = "8ce73664688b00f1cb07ecba44e1e3258e17ac4493695ba239b67a798818f469"


def archive(root, download=False):
    path = root / "M3Forecast.rda"
    if download and not path.exists():
        url = json.loads(data.PINS.read_bytes())["m3"]["url"].replace(
            "M3.rda", path.name
        )
        with data.urlopen(url, timeout=60) as r:
            body = r.read(8_000_000)
        if seal.sha256(body).hexdigest() != ARCHIVE:
            raise ValueError("Unexpected archive")
        with path.open("xb") as f:
            f.write(body)
    if seal.sha(path) != ARCHIVE:
        raise ValueError("Unexpected forecasts")
    return data.load_rda(path)["M3Forecast"]


def measure(matrix, actual, valid):
    if matrix.shape != actual.shape or not np.isfinite(matrix[valid]).all():
        raise ValueError("Incomplete panel")
    delta = np.abs(actual[valid] - matrix[valid])
    size = np.abs(actual[valid]) + np.abs(matrix[valid])
    points = np.zeros(matrix.shape)
    points[valid] = np.divide(
        200 * delta, size, out=np.zeros_like(size), where=size != 0
    )
    return points.sum(axis=1) / valid.sum(axis=1)


def compare(diff, groups):
    rng = np.random.default_rng(572)
    samples = np.zeros(4000)
    for k in sorted(set(groups)):
        values = diff[groups == k]
        for j in range(0, len(samples), 100):
            samples[j : j + 100] += rng.choice(values, (100, len(values))).sum(axis=1)
    return dict(
        mean=float(diff.mean()),
        interval=np.quantile(samples / len(groups), [0.025, 0.975]).tolist(),
        better=int((diff > 1e-10).sum()),
        tied=int((abs(diff) <= 1e-10).sum()),
        worse=int((diff < -1e-10).sum()),
    )


def run(root, forecasts, download=False):
    record = json.loads((HERE / "freeze.json").read_bytes())
    for k, path in [
        ("code", estimator.__file__),
        ("diagram", HERE / "DESIGN.md"),
        ("protocol", HERE / "PLAN.md"),
    ]:
        if record[k] != seal.sha(path):
            raise ValueError("Different freeze inputs")
    doc = seal.load(forecasts, record["receipt"])
    if (
        doc["decisions"] != record["decisions"]
        or doc["solver"] != record["code"]
        or doc["history"] != record["input"]
    ):
        raise ValueError("Changed decision")
    rows = list(data.cases(root, "m3", True))
    keys = [r[0] for r in rows]
    history = [
        dict(id=k, group=g, period=m, horizon=h, values=x.tolist())
        for k, g, m, h, x, _ in rows
    ]
    if seal.sha256(seal.encode(history)).hexdigest() != record["input"] or set(
        keys
    ) != set(doc["forecasts"]):
        raise ValueError("Unexpected history")
    groups = np.array([r[1] for r in rows])
    h = np.array([r[3] for r in rows])
    valid = np.arange(18)[None, :] < h[:, None]
    actual = np.zeros(valid.shape)

    def pack(arrays):
        if [len(v) for v in arrays] != list(h):
            raise ValueError("Wrong horizons")
        a = np.zeros(valid.shape)
        a[valid] = np.concatenate(arrays)
        return a

    actual = pack([r[-1] for r in rows])
    if not np.isfinite(actual).all():
        raise ValueError("Nonfinite actual")
    scores = {}
    for name in doc["forecasts"][keys[0]]:
        dst = pack([doc["forecasts"][k][name] for k in keys])
        scores[name] = measure(dst, actual, valid)
    frames = archive(root, download)
    incomplete = {}
    archived = {}
    for name, frame in frames.items():
        if (
            not frame.index.is_unique
            or not set(frame.index).issubset(keys)
            or list(frame) != [f"V{i}" for i in range(1, 19)]
        ):
            raise ValueError("Changed identifiers")
        values = frame.reindex(keys).to_numpy(dtype=float)
        miss = int((~np.isfinite(values[valid])).sum())
        if miss:
            ok = ~((~np.isfinite(values)) & valid).any(axis=1)
            incomplete[str(name)] = dict(
                missing_points=miss,
                series=int(ok.sum()),
                excluded_groups=sorted(map(str, set(groups[~ok]))),
                score=float(measure(values[ok], actual[ok], valid[ok]).mean())
                if ok.any()
                else None,
                selected_same_rows=float(scores["selected"][ok].mean())
                if ok.any()
                else None,
            )
        else:
            archived[str(name)] = measure(values, actual, valid)
    delta = scores["selected"]

    def summary(v):
        return dict(
            series=float(v.mean()),
            per_point=float(np.average(v, weights=h)),
            groups={str(k): float(v[groups == k].mean()) for k in sorted(set(groups))},
        )

    ranked = sorted(archived, key=lambda k: archived[k].mean())
    return dict(
        protocol=record["protocol"],
        receipt=record["receipt"],
        participant_archive=ARCHIVE,
        n=len(keys),
        points=int(valid.sum()),
        own={k: summary(v) for k, v in scores.items()},
        methods={k: summary(v) for k, v in archived.items()},
        incomplete=incomplete,
        top=ranked[:10],
        beating_selected=int(sum(archived[k].mean() < delta.mean() for k in ranked)),
        earlier_recalculation={
            k: round(float(archived[k].mean()), 2) == v
            for k, v in REFERENCE.items()
            if k in archived
        },
        reductions={
            k: compare(v - delta, groups)
            for k, v in {
                "last": scores["last"],
                "repeat": scores["repeat"],
                **{k: archived[k] for k in ranked[:10]},
            }.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("forecasts", type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    print(seal.encode(run(a.raw, a.forecasts, a.fetch)).decode().strip())
