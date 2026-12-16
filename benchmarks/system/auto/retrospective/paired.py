"""A post hoc comparison of joint training and output averaging, on identical components."""

import argparse
import json
from pathlib import Path
import numpy as np
from ...connectome_grade import compare, read, sha, wp

STUDY = Path(__file__).resolve().parents[2] / "connectome-c113.json"


def audit(root):
    expected = read(STUDY)["confirmation"]
    if read(root / "results.json") != expected:
        raise ValueError("Different confirmation study")
    arrays = {}
    inputs = {}
    for name in ("joint", "equal"):
        path = root / (name + ".npz")
        inputs[name] = sha(path)
        with np.load(path, allow_pickle=False) as bundle:
            data = {k: bundle[k] for k in ("control", "candidate", "unit", "fold")}
        fold = data["fold"]
        if (
            fold.ndim != 1
            or not np.array_equal(data["unit"], np.arange(len(fold)))
            or set(fold) != {0, 1}
        ):
            raise ValueError("Invalid component index")
        for arm, key in (("control", "future_student"), ("candidate", name)):
            x = data[arm]
            if x.shape != (len(fold), 6, 2) or not np.isfinite(x).all():
                raise ValueError("Invalid component moments")
            for f in (None, 0, 1):
                take = x if f is None else x[fold == f]
                report = expected["scored"] if f is None else expected["folds"][str(f)]
                if not np.allclose(
                    wp(take)["targets"], report[key]["targets"], rtol=0, atol=1e-12
                ):
                    raise ValueError("Replayed targets disagree")
        if not np.array_equal(
            data["control"][:, [0, 1, 3]], data["candidate"][:, [0, 1, 3]]
        ):
            raise ValueError("Different weights or outcome moments")
        arrays[name] = data
    a, b = arrays["joint"], arrays["equal"]
    if any(not np.array_equal(a[k], b[k]) for k in ("control", "unit", "fold")):
        raise ValueError("Need the same component controls and order")

    def gain(x, y):
        return wp(x)["wp"] - wp(y)["wp"]

    x, y = a["candidate"], b["candidate"]
    return dict(
        inputs=inputs,
        scope="Retrospective. Joint minus equal output mean on two development folds.",
        components=len(fold),
        rows=expected["scored_rows"],
        by_fold=[gain(x[fold == f], y[fold == f]) for f in (0, 1)],
        by_target=(np.array(wp(x)["targets"]) - wp(y)["targets"]).tolist(),
        combined=compare(x, y, fold, draws=10000),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("confirmation", type=Path)
    print(json.dumps(audit(cli.parse_args().confirmation), indent=2, allow_nan=False))
