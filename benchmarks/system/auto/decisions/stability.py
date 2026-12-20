"""Post hoc paired sensitivity on the same recorded predictions, without refitting."""

from json import dumps
from math import fsum, sqrt

from . import study


def contrast(folds, candidate, control, width):
    """Negative change favors candidate. Exclusions leave decision histories intact."""
    if type(width) is not int or not 1 <= width < len(folds):
        raise ValueError("Keep at least one test block")
    if len(folds) % 2:
        raise ValueError("Two equally long evaluation periods required")
    if any(f["rows"] <= 0 for f in folds):
        raise ValueError("Each test block needs observations")

    def change(parts):
        def rmse(k):
            loss = fsum(x["rows"] * x["scores"][k] ** 2 for x in parts)
            return sqrt(loss / sum(x["rows"] for x in parts))

        return rmse(candidate) - rmse(control)

    mid = len(folds) // 2
    deleted = [
        change(folds[:i] + folds[i + width :])
        for i in range(len(folds) - width + 1)
    ]
    return dict(
        change=change(folds),
        halves=[change(folds[:mid]), change(folds[mid:])],
        omission_range=[min(deleted), max(deleted)],
        remaining_wins=sum(d < 0 for d in deleted),
        windows=len(deleted),
    )


def main():
    study.check()
    out = {}
    for case in study.SERIES:
        folds = study.saved(case)["folds"][8:]
        out[case] = {}
        for lag in (0, 4):
            candidate = f"blend_pooled_clip_lag{lag}"
            out[case][lag] = {
                control: contrast(folds, candidate, control, 7)
                for control in (f"blend_pooled_lag{lag}", "linear_mean")
            }
    print(dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
