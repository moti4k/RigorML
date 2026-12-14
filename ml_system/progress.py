"""Audit repeated work in an endurance history without opening test labels."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import endurance as e


def inspect(folder, expected=None):
    protocol = json.loads((folder/"protocol.json").read_text())
    rows, width = protocol["shape"]
    head = e.digest(protocol)
    paths = sorted(folder.glob("round-*.json"))
    if not 1 <= len(paths) <= 16 or min(rows, width) < 1:
        raise ValueError("Check number of rounds and input dimensions")
    history, first, outputs, labels, changes = [], {}, {}, {}, []
    leader = 1
    for i, path in enumerate(paths, 1):
        rec = json.loads(path.read_text())
        result = rec["result"]
        if (path.name != f"round-{i:02}.json" or head != rec["previous"] or
                rec["digest"] != e.digest([head, result, rec["oof"]])):
            raise ValueError("Missing or altered search round")
        p = np.asarray(rec["oof"], dtype=float)
        if p.shape != (rows,) or not np.isfinite(p).all():
            raise ValueError("Invalid prediction vector")
        if (result["recipe"], result["parent"]) != e.specification(i-1, history):
            raise ValueError("Search path changed")
        algorithm, size, reg = result["recipe"]
        effective = algorithm, min(size, width), float(reg)
        first.setdefault(effective, i)
        # Compare actual held-fold outputs, since two different models can still agree.
        margins = e.digest((p + 0.).tolist())
        outputs.setdefault(margins, []).append(i)
        labels.setdefault(np.packbits(p > 0).tobytes(), []).append(i)
        if result["vs_incumbent"]["passes"]:
            leader = i
            changes.append(i)
        if result["selected"] != leader:
            raise ValueError("Inconsistent winner")
        history.append(result)
        head = rec["digest"]
    if expected and expected != head:
        raise ValueError("History receipt mismatch")
    next_trial = None
    # Only the very next proposal is knowable before its outcome is observed.
    if len(history) < 16:
        (name, cap, alpha), _ = e.specification(len(history), history)
        next_trial = dict(recipe=[name, cap, alpha], same_effective_recipe_as=first.get(
            (name, min(width, cap), float(alpha))))
    if next_trial and next_trial["same_effective_recipe_as"]:
        advice = "The next feature cap repeats an effective recipe. Consider a different mechanism before extending."
    elif next_trial and len(labels) < len(history):
        advice = "Some decisions repeat. Compare complementary errors on development units before extending."
    elif next_trial:
        advice = "The next recipe differs. Check the remaining budget and the worst development fold."
    else:
        advice = "At the trial cap. Freeze the choice before a separate audit. Use a fresh panel for further tuning."
    return dict(metric=protocol["metric"], trials=len(history), generic_selected=leader,
                score_initial=history[0]["score"], score_selected=history[leader-1]["score"],
                distinct_effective_recipes=len(first), distinct_margins=len(outputs),
                identical_margin_groups=[ids for ids in outputs.values() if len(ids)>1],
                distinct_class_decisions=len(labels), replacements=changes,
                mechanisms=dict(Counter(r["recipe"][0] for r in history)),
                next_trial=next_trial, advice=advice,
                scope="Generic development path only. Waveform specialist decisions and external grades are separate.",
                receipt=head)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expect", help="Previously recorded receipt for the complete current prefix")
    args = parser.parse_args()
    try:
        result = inspect(args.folder, args.expect)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
