"""Prepare private numerical exams. Only the packet directory goes to a solver."""

import argparse
import csv
import re
import hashlib
import hmac
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from ..auto.seal import encode, load, save, sha


def fingerprint(frame):
    """Treat numeric strings and numbers alike. Include neither row order nor index."""
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column")
    out = pd.DataFrame(index=frame.index)
    for k in frame:
        s = (
            frame[k]
            .astype("string")
            .str.strip()
            .str.normalize("NFKC")
            .replace("", pd.NA)
        )
        numeric = pd.to_numeric(s, errors="coerce")
        if s.notna().equals(numeric.notna()):
            if not np.isfinite(numeric.dropna().to_numpy(dtype=float)).all():
                raise ValueError("Nonfinite feature")
            n = numeric.astype(float).to_numpy(copy=True)
            n[n == 0] = 0
            out[k] = n
        else:
            out[k] = s.str.casefold()
    return pd.util.hash_pandas_object(out, index=False).to_numpy()


def pack(
    root,
    *,
    frame,
    target,
    held,
    units,
    split,
    spec,
    secret,
    label_time=None,
    decision_time=None,
):
    """Prepare a task once. Groups must be disjoint or the boundary strictly causal."""
    if not isinstance(secret, bytes) or len(secret) < 32:
        raise ValueError("A private random key of at least 32 bytes is required")
    if (
        target not in frame
        or not frame.columns.is_unique
        or "token" in frame
        or "answer" in frame
    ):
        raise ValueError("Check feature names")
    if any(not isinstance(c, str) or not c.strip() for c in frame):
        raise ValueError("Use nonempty string column names")
    if not frame.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError("Reset the row index before partitioning")
    for k in (
        "family",
        "source",
        "license",
        "source_sha256",
        "brief",
        "unit",
        "difficulty",
        "constraint",
    ):
        if not isinstance(spec.get(k), str) or not spec[k].strip():
            raise ValueError(f"Missing {k}")
    members = spec.get("payload_sha256")
    if (
        not isinstance(members, list)
        or not members
        or not all(
            isinstance(h, str) and re.fullmatch("[a-f0-9]{64}", h)
            for h in [spec["source_sha256"], *members]
        )
    ):
        raise ValueError("Supply the raw archive and each data member SHA256")
    margin = spec["margin"]
    if isinstance(margin, bool) or not math.isfinite(margin) or margin <= 0:
        raise ValueError("Declare a positive absolute tie margin")
    for a in (units, held, label_time, decision_time):
        if isinstance(a, pd.Series) and not a.index.equals(frame.index):
            raise ValueError("Misaligned split key")
    mask = np.asarray(held)
    u = pd.Series(units)
    if (
        mask.dtype != bool
        or mask.shape != (len(frame),)
        or not mask.any()
        or mask.all()
    ):
        raise ValueError("Use a nonempty boolean holdout")
    if len(u) != len(mask) or u.isna().any() or u.astype(str).str.strip().eq("").any():
        raise ValueError("Missing comparison unit")
    u = u.astype(str)
    if set(u[mask]) & set(u[~mask]):
        raise ValueError("Shared comparison units")
    if split == "time":
        times = []
        for a in (decision_time, label_time):
            v = np.asarray(a)
            if v.shape != mask.shape or v.dtype.kind not in "iu":
                raise ValueError("Supply integer decision and label availability times")
            times.append(v)
        decision, available = times
        if (
            np.any(available < decision)
            or available[~mask].max() >= decision[mask].min()
        ):
            raise ValueError("Training labels not available before first held decision")
    elif split != "group" or label_time is not None or decision_time is not None:
        raise ValueError("Choose group or time")
    x = frame.drop(columns=target)
    if not len(x.columns) or x.isna().all(axis=1).any():
        raise ValueError("Missing predictors")
    keys = fingerprint(x)
    if set(keys[mask]) & set(keys[~mask]):
        raise ValueError("Repeated feature rows cross boundary")
    y = frame[target]
    if y.isna().any():
        raise ValueError("Missing answer")
    if spec["metric"] == "log_loss":
        labels = sorted(set(y[~mask].astype(str)))
        if len(labels) < 2 or set(y[mask].astype(str)) - set(labels):
            raise ValueError("Target outside training label set")
        y = y.astype(str).map({k: i for i, k in enumerate(labels)})
        outputs = [f"p{i}" for i in range(len(labels))]
    elif spec["metric"] in ("rmse", "mae"):
        labels = []
        outputs = ["prediction"]
        y = pd.to_numeric(y, errors="raise").astype(float)
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite answers")
    else:
        raise ValueError("Unsupported prediction type")

    def token(i):
        return hmac.new(secret, encode([spec["family"], int(i)]), "sha256").hexdigest()[
            :32
        ]

    tokens = [token(i) for i in range(len(frame))]
    x.insert(0, "token", tokens)
    train = x[~mask].assign(answer=y[~mask]).sort_values("token")
    test = x[mask].sort_values("token")
    answers = pd.DataFrame(dict(token=x.token, answer=y, unit=u))[mask].sort_values(
        "token"
    )
    root = Path(root)
    if root.exists():
        raise ValueError("Use a new private case directory")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        base = Path(tmp) / "case"
        packet = base / "packet"
        packet.mkdir(parents=True)
        base.chmod(0o700)
        train.to_csv(packet / "train.csv", index=False)
        test.to_csv(packet / "query.csv", index=False)
        answers.to_csv(base / "answers.csv", index=False)
        card = {k: spec[k] for k in ("brief", "constraint", "unit", "metric", "margin")}
        card.update(split=split, classes=len(labels), output=["token", *outputs])
        save(packet / "task.json", card)
        meta = dict(
            schema=1,
            spec=spec,
            split=split,
            fit=len(train),
            queries=len(test),
            held_units=u[mask].nunique(),
            labels=labels,
            code=sha(__file__),
            partition=hashlib.sha256(mask.tobytes()).hexdigest(),
            files={
                f.relative_to(base).as_posix(): sha(f)
                for f in base.rglob("*")
                if f.is_file()
            },
        )
        pin = save(base / "case.json", meta)
        base.rename(root)
    return pin


def verify(root, expected):
    root = Path(root)
    meta = load(root / "case.json", expected)
    names = {"packet/train.csv", "packet/query.csv", "packet/task.json", "answers.csv"}
    if (
        meta["schema"] != 1
        or meta["code"] != sha(__file__)
        or set(meta["files"]) != names
    ):
        raise ValueError("Changed evaluator or case format")
    paths = list(root.rglob("*"))
    if (
        root.is_symlink()
        or any(
            f.is_symlink() or (not f.is_file() and f != root / "packet") for f in paths
        )
        or {f.relative_to(root).as_posix() for f in paths}
        != names | {"packet", "case.json"}
    ):
        raise ValueError("Unexpected packet contents")
    if any(sha(root / k) != v for k, v in meta["files"].items()):
        raise ValueError("Changed input")
    return meta


def panel(cases):
    """Check all independent families together, before exposing even one task."""
    seen = set()
    pins = []
    for root, pin in cases:
        spec = verify(root, pin)["spec"]
        ids = {
            ("family", " ".join(spec["family"].casefold().split())),
            ("digest", spec["source_sha256"]),
        }
        ids.update(("digest", h) for h in spec["payload_sha256"])
        if seen & ids:
            raise ValueError("Repeated family, archive or data member")
        seen.update(ids)
        pins.append(pin)
    if not pins:
        raise ValueError("Empty panel")
    return hashlib.sha256(encode(sorted(pins))).hexdigest()


def grade(root, expected, predictions):
    """Evaluator only. Use after the coordinator has locked every arm."""
    root = Path(root)
    meta = verify(root, expected)
    card = json.loads((root / "packet/task.json").read_bytes())
    truth = pd.read_csv(
        root / "answers.csv", dtype={"token": str, "unit": str}, keep_default_na=False
    )
    with Path(predictions).open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        values = []
        try:
            if next(rows, None) != card["output"]:
                raise ValueError("Invalid prediction header")
            for row in rows:
                if len(row) != len(card["output"]) or len(values) >= meta["queries"]:
                    raise ValueError("Unexpected prediction dimensions")
                values.append(row)
        except csv.Error as exc:
            raise ValueError("Invalid prediction CSV") from exc
    pred = pd.DataFrame(values, columns=card["output"])
    if (
        list(pred) != card["output"]
        or pred.token.duplicated().any()
        or set(pred.token) != set(truth.token)
        or len(pred) != meta["queries"]
    ):
        raise ValueError(
            "Expected exactly one prediction per held token and the prescribed columns"
        )
    arr = pred.set_index("token").loc[truth.token].to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Invalid prediction")
    if card["metric"] == "log_loss":
        if np.any((arr < 0) | (arr > 1)) or not np.allclose(
            arr.sum(axis=1), 1, atol=1e-8, rtol=0
        ):
            raise ValueError("Invalid probabilities")
        loss = -np.log(
            np.clip(
                arr[np.arange(len(arr)), truth.answer.to_numpy(dtype=int)], 1e-15, 1
            )
        )
    else:
        loss = np.abs(arr[:, 0] - truth.answer.to_numpy(dtype=float))
        if card["metric"] == "rmse":
            loss = loss**2
    unit_loss = pd.Series(loss).groupby(truth.unit).mean()
    score = float(unit_loss.mean())
    if not math.isfinite(score):
        raise ValueError("Invalid loss")
    if card["metric"] == "rmse":
        score = math.sqrt(score)
    return dict(
        metric=card["metric"],
        score=score,
        units=len(unit_loss),
        rows=len(loss),
        case=expected,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--expect", required=True)
    a = parser.parse_args()
    meta = verify(a.case, a.expect)
    print(json.dumps({k: meta[k] for k in ("fit", "queries", "held_units", "split")}))


if __name__ == "__main__":
    main()
