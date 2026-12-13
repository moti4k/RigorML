"""Exercise release and rollback on deliberately favorable simulated mechanisms only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ml_system import evolution, lab
from ml_system.sealed import read


def protocol(folder):
    def generate(name, dimensions, offset, transform, grouped=True, development=False):
        rng = np.random.default_rng(103 + offset)
        x = rng.uniform(-1, 1, (840, dimensions))
        frame = pd.DataFrame(x, columns=[f"v{i}" for i in range(dimensions)])
        frame["noise"] = rng.normal(size=len(x))
        frame.loc[frame.index % 8 == 3, "noise"] = np.nan
        frame["target"] = transform(x).sum(axis=1) + rng.normal(0, .1, len(x))
        task = dict(name="sensor", target="target", metric="rmse", split="group" if grouped else "iid")
        if grouped:
            frame["unit"] = np.arange(len(frame))//7
            task["group"] = "unit"
        file = folder / f"{name}.csv"
        if not file.exists():
            frame.to_csv(file, index=False)
        return dict(csv=str(file.resolve()), family="simulation-" + name,
                    config=dict(task=task, brief="Estimate a continuous response on independent units.",
                                seed=42, folds=3, max_fits=24 if development else 12))
    train = generate("quadratic", 5, 0, np.square, development=True)
    cases = [generate("sine", 6, 1, lambda x: np.sin(3*x)),
             generate("exponential", 7, 2, lambda x: np.exp(2*x)),
             generate("saturation", 5, 3, lambda x: np.tanh(4*x)),
             generate("cosine", 4, 4, lambda x: np.cos(3*x)),
             generate("elbow", 9, 5, np.abs),
             generate("outside", 6, 6, np.square, grouped=False)]
    return dict(research=[train], cycles=[dict(level="skill", scope="group", cases=cases)],
                minimum=.002, severe=.05, purpose="contest", max_fits=168)


def rehearse(folder, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    config, root = folder / "plan.json", folder / "synthetic-only"
    lab.bind(config, protocol(folder))
    result = evolution.cycle(root, config, jobs)
    if len(result) == 2:
        evolution.rollback(root, result[0]["version"])
    events = evolution.records(root)
    if events[-1]["version"] != events[0]["version"]:
        raise ValueError("Rollback failed")
    return dict(scope="simulated mechanism test only", actions=[e["action"] for e in events],
                comparison=events[1]["result"], rollback=events[-1]["version"],
                supervisor=read(root / "registration.json")["supervisor"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--jobs", default=1, type=int)
    args = cli.parse_args()
    lab.bind(args.folder / "result.json", rehearse(args.folder, args.jobs))
