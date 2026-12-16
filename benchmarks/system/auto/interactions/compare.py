"""Audit two reproductions against the published per-series results, ignoring CPU time."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .study import HERE
from ml_system.auto import seal


def compare(actual, expected):
    if (
        actual["meets_bar"] != expected["meets_bar"]
        or actual["panels"].keys() != expected["panels"].keys()
    ):
        raise ValueError("Changed family list or conclusion")
    report = {}
    for key, panel in actual["panels"].items():
        archive = expected["panels"][key]
        if panel["omitted"] != archive["omitted"] or len(panel["records"]) != len(
            archive["records"]
        ):
            raise ValueError(f"{key} coverage changed")
        errors = []
        for r, q in zip(panel["records"], archive["records"]):
            if r.keys() != q.keys() or r["mse"].keys() != q["mse"].keys():
                raise ValueError("Changed error panel")
            for label in (
                "index",
                "pair",
                "n",
                "missing",
                "fit_end",
                "test_start",
                "simple",
            ):
                if r.get(label) != q.get(label):
                    raise ValueError(f"{key} changed row or model at {label}")
            for group in ("large", "rest"):
                if group in r and r[group]["by_error"] != q[group]["by_error"]:
                    raise ValueError("Changed failure modes")
            for label, x in r["mse"].items():
                ref = q["mse"][label]
                errors.append(abs(x - ref) / max(1e-14, abs(ref)))
        if not np.isfinite(errors).all() or max(errors) >= 1e-6:
            raise ValueError(f"{key} MSE changed")
        for arm, ref in archive["summary"].items():
            if "median" in ref:
                for label in ("wins", "ties", "losses"):
                    if panel["summary"][arm][label] != ref[label]:
                        raise ValueError(f"{key} changed comparison {arm} {label}")
        report[key] = dict(count=len(errors), max_scaled_difference=max(errors))
    return report


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("choice", "first", "second"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    first = json.loads(args.first.read_bytes())
    choice = seal.load(args.choice, first["choice"])
    expected = json.loads((HERE / "choice.json").read_bytes())
    if (
        choice["selected"] != expected["selected"]
        or choice["development"] != expected["development"]
    ):
        raise ValueError("Different source cohort or selected mechanism")
    for p, q in (
        (first, "results.json"),
        (json.loads(args.second.read_bytes()), "second.json"),
    ):
        print(
            json.dumps(compare(p, json.loads((HERE / q).read_bytes())), sort_keys=True)
        )


if __name__ == "__main__":
    main()
