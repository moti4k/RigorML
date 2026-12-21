"""Check whether a finalist survives a change in training history."""

from hashlib import sha256
from pathlib import Path
import json
from math import fsum, sqrt

from . import seal, shortlist


def choose(earlier, recent):
    """Minimize the largest excess loss over the winner at each training size."""
    if not earlier or set(earlier) != set(recent):
        raise ValueError("Both fits must offer exactly the same choices")
    if not all(
        shortlist._number(v) and v >= 0
        for table in (earlier, recent)
        for v in table.values()
    ):
        raise ValueError("Use finite nonnegative losses")
    a, b = min(earlier.values()), min(recent.values())
    gaps = {k: max(earlier[k] - a, recent[k] - b) for k in recent}
    return dict(
        recent=min(recent, key=recent.get),
        earlier=min(earlier, key=earlier.get),
        average=min(recent, key=lambda k: earlier[k] + recent[k]),
        minimax=min(recent, key=lambda k: (gaps[k], recent[k])),
    )


def compare(early, late):
    """Compare two banks of out-of-fit predictions on identical validation rows."""

    def read(table):
        y, _, binary = shortlist._validate(table)
        result = {}
        for name, p in sorted(table["predictions"].items()):
            v = fsum(shortlist.losses(binary, y, p)) / len(y)
            result[name] = v if binary else sqrt(v)
        return result

    a, b = read(early), read(late)
    if any(early[k] != late[k] for k in ("rows", "split", "metric", "control", "goal")):
        raise ValueError(
            "Use the same decision, target rows, blocks, control and metric"
        )
    return dict(
        scope="Development only. Check both fits precede the same validation rows. Freeze the choice before a further refit.",
        metric=early["metric"],
        rows=len(early["rows"]),
        earlier=a,
        recent=b,
        choices=choose(a, b),
        receipts=[sha256(seal.encode(t)).hexdigest() for t in (early, late)],
    )


def bind(cmds):
    p = cmds.add_parser("refit-choice", help=__doc__)
    p.add_argument("earlier", type=Path)
    p.add_argument("recent", type=Path)


def main(a):
    from .team import parse

    print(
        json.dumps(
            compare(parse(a.earlier), parse(a.recent)), allow_nan=False, indent=2
        )
    )
