"""Train only from an already prepared public split. The grader runs separately."""
import argparse
from pathlib import Path
import pandas as pd

from ml_system.challenge import seal
from ml_system.fit_budget import sha
from ml_system import fewshot


def submit(public, output, seed):
    train = pd.read_csv(public / "train.csv")
    test = pd.read_csv(public / "test.csv")
    columns = list(pd.read_csv(public / "sample_submission.csv", nrows=0).columns)
    features = train.drop(columns=["species", "id"])
    if not test.id.is_unique or set(test.columns) != {"id", *features}:
        raise ValueError("Invalid serving schema")
    classes, predictions, weights = fewshot.solve(features.to_numpy(float), train.species.to_numpy(),
                                                  test[features.columns].to_numpy(float), seed)
    table = pd.DataFrame(predictions, columns=classes)
    table.insert(0, "id", test.id)
    output.mkdir(exist_ok=True, parents=True)
    submission = output / "submission.csv"
    table[columns].to_csv(submission, index=False, mode="x")
    seal(output / "entry.json", dict(seed=seed, model=sha(Path(fewshot.__file__)), weights=weights,
                                     inputs={k: sha(public / k) for k in ("train.csv", "test.csv", "sample_submission.csv")},
                                     submission=sha(submission)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("public", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed", type=int, required=True)
    args = cli.parse_args()
    submit(args.public, args.output, args.seed)
