"""Extend exactly the same minibatch streams. Charge a prefix replay for every recipe."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from ml_system.auto.seal import load, save, sha
from . import fit

HERE = Path(__file__).parent
ORIGINAL = "43b2a443dae88355c93f60b4eb6574657cf11ffa860a82edfa69ca51e90ec7f9"


def extend(args):
    raw, case = args
    fit.torch.set_num_threads(1)
    fit.torch.use_deterministic_algorithms(True)
    name, seed = case["name"], case["seed"]
    x0, y0 = fit.read(raw, name, "TRAIN")
    _, labels = np.unique(y0, return_inverse=True)
    split = fit.split(x0, labels)
    x, y = fit.features(x0), fit.torch.as_tensor(labels)
    curves = {}
    original = fit.STEPS
    try:
        fit.STEPS = (4, 16, 64, 256, 512, 1024)
        for key in fit.RECIPES:
            curve = fit.train(x, y, split["full"], split["check"], seed, key, None)[
                "curve"
            ]
            errors = [
                abs(
                    curve[str(s)]["loss"]
                    - case["curves"]["full"][key]["curve"][str(s)]["loss"]
                )
                for s in original
            ]
            if max(errors) > 1e-6:
                raise ValueError(f"Different prefix {name}/{key}")
            curves[key] = dict(
                max_error=max(errors), endpoints={s: curve[s] for s in ("512", "1024")}
            )
    finally:
        fit.STEPS = original
    print(name, seed, flush=True)
    return dict(name=name, seed=seed, recipes=curves)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("curves", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--expect", default=ORIGINAL)
    a = cli.parse_args()
    base = load(a.curves, a.expect)
    if base["source"] != fit.source():
        raise ValueError("Wrong training code")
    stamp = dict(code=sha(__file__), original=a.expect, protocol=sha(HERE / "LONG.md"))
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(extend, [(a.raw, c) for c in base["cases"]]))
    print(save(a.out, dict(source=stamp, cases=rows)))
