"""Validate a classification CSV against a sample submission or an ordered query."""

from csv import reader, Error
from hashlib import sha256
from itertools import zip_longest
import json
from math import fsum, isfinite
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def header(rows):
    fields = next(rows, [])
    if (
        not fields
        or any(not f.strip() for f in fields)
        or len(set(fields)) != len(fields)
    ):
        raise ValueError("Missing or repeated column name")
    return fields


def check(predictions, reference, *, key=None, columns=None, expect=None):
    if (key is None) == (columns is None):
        raise ValueError("Choose a template with an ID or a query with output columns")
    before = [digest(p) for p in (reference, predictions)]
    count = 0
    identifiers = set()
    try:
        with reference.open(encoding="utf-8-sig", newline="") as src, predictions.open(
            encoding="utf-8-sig", newline=""
        ) as out:
            template = reader(src, strict=True)
            data = reader(out, strict=True)
            original = header(template)
            target = header(data)
            if key is not None:
                if key not in original or original != target:
                    raise ValueError(
                        "Expected the template header, in order, including the ID"
                    )
                index = original.index(key)
            elif target != list(columns):
                raise ValueError("Unexpected output columns or order")
            probabilities = [f for f in target if f != key]
            if not probabilities:
                raise ValueError("Missing probabilities")
            for count, (left, right) in enumerate(zip_longest(template, data), start=1):
                if (
                    left is None
                    or right is None
                    or len(left) != len(original)
                    or len(right) != len(target)
                ):
                    raise ValueError(
                        f"Missing, extra or malformed record at row {count}"
                    )
                if key is not None:
                    identifier = right.pop(index)
                    if (
                        not identifier.strip()
                        or identifier in identifiers
                        or identifier != left[index]
                    ):
                        raise ValueError(
                            f"Invalid, repeated or out-of-order ID at row {count}"
                        )
                    identifiers.add(identifier)
                try:
                    values = list(map(float, right))
                except ValueError:
                    raise ValueError(
                        f"Expected numeric probabilities at row {count}"
                    ) from None
                if any(not isfinite(x) or not 0 <= x <= 1 for x in values):
                    raise ValueError(
                        f"Probability outside the valid range at row {count}"
                    )
                if len(values) > 1 and abs(fsum(values) - 1) > 1e-6:
                    raise ValueError(
                        f"Class probabilities must sum to one at row {count}"
                    )
    except Error as exc:
        raise ValueError("Malformed CSV") from exc
    if not count or before != [digest(p) for p in (reference, predictions)]:
        raise ValueError("Empty or changing export")
    result = dict(
        rows=count,
        outputs=probabilities,
        key=key,
        reference_sha256=before[0],
        file_sha256=before[1],
        alignment="template_ids" if key is not None else "row_count_only",
    )
    result["receipt"] = sha256(
        json.dumps(result, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if expect is not None and expect != result["receipt"]:
        raise ValueError("Changed inputs or predictions since the recorded export")
    return result


def bind(cmds):
    cli = cmds.add_parser("check-probabilities", help=__doc__)
    cli.add_argument("predictions", type=Path)
    cli.add_argument(
        "reference",
        type=Path,
        help="Sample submission for --id or original query for --columns",
    )
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--id", dest="key", help="Unique template ID, checked as text")
    mode.add_argument(
        "--columns",
        nargs="+",
        help="Exact output order for unkeyed predictions. Only row count can be checked.",
    )
    cli.add_argument(
        "--expect", help="Receipt of the original prediction and reference files"
    )


def main(a):
    print(
        json.dumps(
            check(
                a.predictions,
                a.reference,
                key=a.key,
                columns=a.columns,
                expect=a.expect,
            )
        )
    )
