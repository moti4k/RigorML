"""Refit the source bank, primary panel and sensitivity on the exact CSV snapshots."""

from pathlib import Path
from .evaluate import evaluate_all
from .freeze import read
from .prepare import prepare
from .review import summarize
from .stress import measure
from .tasks import digest


def same(actual, expected):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError("Record layout changed")
        for key in expected:
            if key != "seconds":
                same(actual[key], expected[key])
    elif actual != expected:
        raise ValueError("Different numerical outcome or prediction digest")


def main():
    root = Path(".")
    lock = (root / "lock").read_text().strip()
    if (
        digest(read(root / "scores.json"))
        != (root / "result.sha256").read_text().strip()
    ):
        raise ValueError("Unexpected results")
    summarize(root, lock)
    same(prepare(root / "raw"), read(root / "profiles.json"))
    same(evaluate_all(root, root / "raw", lock), read(root / "scores.json"))
    same(measure(root), read(root / "stress.json"))
    print("Source and target prediction digests and both split repeats reproduced.")


if __name__ == "__main__":
    main()
