"""Two-process worked example for the pinned UCI workbook. See energy-protocol.md."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = "499441eee27929a4b00417f58fd8c63c9cc14b8a71520cd0dd27fcb626738351"


def data(path, grade):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Check UCI archive version")
    with ZipFile(BytesIO(raw)) as z, ZipFile(BytesIO(z.read("ENB2012_data.xlsx"))) as workbook:
        xml = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    lookup = {
        c.attrib["r"]: c for c in xml.findall(".//{*}c")}
    x = np.array([[float(lookup[col+str(i)].findtext("{*}v")) for col in "ABCDEFGH"]
                  for i in range(2, 770)])
    geo, group = np.unique(x[:, :5], axis=0, return_inverse=True)
    if len(geo) != 12 or not np.isfinite(x).all():
        raise ValueError("Check building geometry")
    test = np.isin(group, [1, 5, 9])
    y = np.full(len(x), np.nan)
    for i in np.flatnonzero(test == grade):
        y[i] = float(lookup["I"+str(i+2)].findtext("{*}v"))
    if not np.isfinite(y[test == grade]).all():
        raise ValueError("Missing target")
    return x, group, test, y


def rmse(a, b):
    return float(np.mean((a-b) ** 2) ** .5)


def train(x, group, test, y):
    wall, roof, height, glazing = x[:, [2, 3, 4, 6]].T
    envelope = np.column_stack([x, wall*glazing, glazing == 0, height*wall, height*roof,
                                height*glazing, height*(glazing > 0)])
    args = dict(n_estimators=200, random_state=74, n_jobs=1)
    def linear():
        return make_pipeline(StandardScaler(), Ridge(alpha=1.))

    dev = x[~test]
    summary = dict(n=len(dev), unique=len(np.unique(dev, axis=0)), missing=int(np.isnan(dev).sum()),
                   centered_rank=int(np.linalg.matrix_rank(dev-dev.mean(axis=0))),
                   geometry_counts=np.bincount(group[~test]).tolist(),
                   heating_range=[float(np.min(y[~test])), float(np.max(y[~test]))])
    scores, forecasts, fits = {}, {}, 0
    for name, model, z in [("forest", RandomForestRegressor(**args), x),
                           ("extra", ExtraTreesRegressor(**args), x),
                           ("ridge", linear(), x), ("envelope", linear(), envelope)]:
        oof = np.full(len(y), np.nan)
        for g in np.unique(group[~test]):
            val = group == g
            fit = ~test & ~val
            oof[val] = model.fit(z[fit], y[fit]).predict(z[val])
            fits += 1
        scores[name] = rmse(y[~test], oof[~test])
        forecasts[name] = model.fit(z[~test], y[~test]).predict(z[test]).tolist()
        fits += 1
    return dict(data=SOURCE, eda=summary, fits=fits, dev=scores, selected=min(scores, key=scores.get),
                predictions=forecasts)


def grade(record, group, test, y):
    forecast = record.pop("predictions")
    for g in ["all", *np.unique(group[test])]:
        m = np.ones(test.sum(), dtype=bool) if g == "all" else group[test] == g
        record[str(g)] = {k: rmse(y[test][m], np.asarray(p)[m]) for k, p in forecast.items()}
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("lock", type=Path)
    cli.add_argument("--expect")
    args = cli.parse_args()
    start = time.monotonic()
    if args.expect is not None:
        raw = args.lock.read_bytes()
        if sha256(raw).hexdigest() != args.expect:
            raise ValueError("Changed prediction file")
        _, group, test, y = data(args.archive, True)
        result = grade(json.loads(raw), group, test, y)
    else:
        raw = json.dumps(train(*data(args.archive, False)), allow_nan=False).encode()
        with args.lock.open("xb") as f:
            f.write(raw)
        result = dict(receipt=sha256(raw).hexdigest())
    print(json.dumps(dict(result, seconds=time.monotonic()-start), allow_nan=False))
