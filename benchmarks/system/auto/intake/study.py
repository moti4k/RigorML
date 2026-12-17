"""Two-process exploratory study. Keep the receipt and forecast lock outside the repo."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import sklearn

from examples.research import group_surfaces
from ml_system.auto import support


DIGEST = {
    "air": "5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c",
    "energy": "499441eee27929a4b00417f58fd8c63c9cc14b8a71520cd0dd27fcb626738351",
    "yacht": "aa52b68f88c4bb552187a53ef4c5753fa178f6a36035a3771c5bc04e078487ac",
}
TASKS = ["air", "heating", "cooling", "yacht"]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(root, task, grade):
    key = "energy" if task in ("heating", "cooling") else task
    raw = (root / (key + ".zip")).read_bytes()
    if sha(raw) != DIGEST[key]:
        raise ValueError("Unexpected data archive")
    with ZipFile(BytesIO(raw)) as z:
        if key == "energy":
            with ZipFile(BytesIO(z.read("ENB2012_data.xlsx"))) as book:
                xml = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
            cells = {c.attrib["r"]: c for c in xml.findall(".//{*}c")}

            def value(i, col):
                return float(cells[col + str(i + 2)].findtext("{*}v"))

            x = np.array([[value(i, col) for col in "ABCDEFGH"] for i in range(768)])

            def outcome(i):
                return value(i, "I" if task == "heating" else "J")

        else:
            name = (
                "airfoil_self_noise.dat" if key == "air" else "yacht_hydrodynamics.data"
            )
            rows = [r.split() for r in z.read(name).splitlines() if r.strip()]
            x = np.array([r[:-1] for r in rows], float)

            def outcome(i):
                return float(rows[i][-1])

    ids = x[:, [1, 2]] if task == "air" else x[:, :5]
    group = np.unique(ids, axis=0, return_inverse=True)[1].reshape(-1)
    test = group % 4 == 1
    y = np.array([outcome(i) for i in np.flatnonzero(test == grade)])
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("Incomplete task")
    return x, group, test, y


def freeze(root, task):
    start = time.monotonic()
    x, group, test, y = read(root, task, False)
    inputs = x[~test], y, group[~test]
    prepared = time.monotonic()
    report = support.compare(*inputs, extra=group_surfaces.predict)
    selected = time.monotonic()
    pred = support.models(*inputs, x[test])
    pred["surfaces"] = group_surfaces.predict(*inputs, x[test])
    times = dict(
        load=prepared - start, cv=selected - prepared, refit=time.monotonic() - selected
    )
    return dict(
        report=report,
        test_indices=np.flatnonzero(test).tolist(),
        seconds=times,
        predictions={k: v.tolist() for k, v in pred.items()},
    )


def grade(root, task, frozen):
    x, group, test, y = read(root, task, True)
    report = frozen["report"]
    pred = frozen["predictions"]
    if (
        np.flatnonzero(test).tolist() != frozen["test_indices"]
        or set(pred) != set(report["rmse"]["groups"])
        or any(
            np.shape(p) != y.shape or not np.isfinite(p).all() for p in pred.values()
        )
    ):
        raise ValueError("Invalid prediction lock")
    errors = {k: np.square(y - p) for k, p in pred.items()}
    rmse = support.scores(errors)
    gap = {k: rmse[v] - min(rmse.values()) for k, v in report["choices"].items()}
    return dict(
        **report,
        seconds=frozen["seconds"],
        outer_rows=len(y),
        outer_groups=len(np.unique(group[test])),
        outer_rmse=rmse,
        outer_bootstrap=support.bootstrap(errors, group[test]),
        hindsight_gap=gap
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--expect")
    args = parser.parse_args()
    code = {
        Path(p).name: sha(Path(p).read_bytes())
        for p in (__file__, support.__file__, group_surfaces.__file__)
    }
    if args.expect is None:
        payload = dict(
            code=code,
            numpy=np.__version__,
            sklearn=sklearn.__version__,
            tasks={task: freeze(args.root, task) for task in TASKS},
        )
        raw = json.dumps(payload, allow_nan=False).encode()
        with args.lock.open("xb") as file:
            file.write(raw)
        print(sha(raw))
        return
    raw = args.lock.read_bytes()
    if sha(raw) != args.expect:
        raise ValueError("Receipt mismatch")
    payload = json.loads(raw)
    if payload["code"] != code:
        raise ValueError("Source changed")
    payload["tasks"] = {
        task: grade(args.root, task, payload["tasks"][task]) for task in TASKS
    }
    print(json.dumps(dict(**payload, receipt=args.expect), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
