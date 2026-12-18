"""Private reranking exercises. Only packet/ may be exposed to a solver."""

import csv
import hashlib
import hmac
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from ..auto.seal import encode, load, save, sha
from . import exam


def ndcg(gains, scores, k):
    """Linear gains. Average over all permutations of tied scores, including at k."""
    y = np.asarray(gains, dtype=float)
    s = np.asarray(scores, dtype=float)
    if type(k) is not int or k < 1 or y.ndim != 1 or len(y) < 2 or s.shape != y.shape:
        raise ValueError(
            "Expected a query with at least two candidates and a positive cutoff"
        )
    if (
        not np.isfinite(y).all()
        or not np.isfinite(s).all()
        or (y < 0).any()
        or y.max() == 0
    ):
        raise ValueError(
            "Expected finite scores and nonnegative gains with a positive maximum"
        )
    y = y / y.max()
    d = 1 / np.log2(2 + np.arange(min(k, len(y))))
    ideal = np.sort(y)[::-1][: len(d)] @ d
    order = np.lexsort((y, -s))
    starts = np.r_[0, np.flatnonzero(s[order][1:] != s[order][:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(y)])
    means = np.add.reduceat(y[order], starts) / lengths
    return float((np.repeat(means, lengths)[: len(d)] @ d) / ideal)


def pack(
    root,
    *,
    frame,
    target,
    queries,
    query_columns,
    held,
    units,
    spec,
    secret,
    decision_time=None,
    label_time=None
):
    """Prepare a fixed candidate set. Raw query and comparison keys stay private."""
    if isinstance(query_columns, str):
        raise ValueError("Supply query columns as a sequence of names")
    names = list(query_columns)
    if (
        not names
        or len(set(names)) != len(names)
        or not set(names) < set(frame.columns) - {target}
    ):
        raise ValueError("Declare query features and at least one candidate feature")
    if "request" in frame or not isinstance(
        queries, (list, tuple, np.ndarray, pd.Series, pd.Index)
    ):
        raise ValueError("Missing query IDs or reserved column")
    if isinstance(queries, pd.Series) and not queries.index.equals(frame.index):
        raise ValueError("Misaligned queries")
    q = pd.Series(queries)
    if len(q) != len(frame) or q.isna().any() or q.astype(str).str.strip().eq("").any():
        raise ValueError("Missing query ID")
    q = q.astype(str)
    if spec.get("metric") != "ndcg" or type(spec.get("k")) is not int or spec["k"] < 1:
        raise ValueError("Use ndcg with a positive integer cutoff")
    if not 0 < spec["margin"] < 1:
        raise ValueError("Tie margin must lie between zero and one")
    y = pd.to_numeric(frame[target], errors="raise").astype(float)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid relevance")
    signature = exam.fingerprint(frame[names])
    index = pd.DataFrame(dict(q=q, gain=y, unit=units, signature=signature, held=held))
    if decision_time is not None:
        index["time"] = decision_time
    grouped = index.groupby("q")
    if (grouped.size() < 2).any() or (grouped.gain.max() <= 0).any():
        raise ValueError("Each query needs multiple candidates and a relevant result")
    if (grouped.nunique().drop(columns="gain") > 1).any().any():
        raise ValueError("Each query must have one context, split, time and unit")
    if index.groupby("signature").held.nunique().gt(1).any():
        raise ValueError("Repeated query context crosses the split")
    pairs = exam.fingerprint(frame.drop(columns=target))
    if index.assign(pair=pairs).duplicated(["q", "pair"]).any():
        raise ValueError("Duplicate candidate within query")
    root = Path(root)
    if root.exists():
        raise ValueError("Use a new private case directory")
    root.parent.mkdir(parents=True, exist_ok=True)
    split = "time" if decision_time is not None or label_time is not None else "group"
    # Reuse the frozen numeric packer's split guards, row tokens and float
    # serialization in a private staging directory. Never publish its metric.
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        base = Path(tmp) / "stage"
        row_spec = dict(spec, metric="mae")
        pin = exam.pack(
            base,
            frame=frame,
            target=target,
            held=held,
            units=units,
            split=split,
            spec=row_spec,
            secret=secret,
            label_time=label_time,
            decision_time=decision_time,
        )
        meta = exam.verify(base, pin)
        packet = base / "packet"

        # Query keys are independent of candidate order and original IDs.
        def request(key):
            return hmac.new(
                secret, encode(["request", spec["family"], key]), "sha256"
            ).hexdigest()[:32]

        masks = np.asarray(held)
        tokens = [
            hmac.new(secret, encode([spec["family"], i]), "sha256").hexdigest()[:32]
            for i in range(len(q))
        ]
        requests = pd.Series(
            q.map({key: request(key) for key in q.unique()}).to_numpy(), index=tokens
        )
        for file in (packet / "train.csv", packet / "query.csv", base / "answers.csv"):
            rows = pd.read_csv(file, dtype=str, keep_default_na=False)
            keys = rows.token.map(requests)
            if keys.isna().any():
                raise ValueError("Unknown row encoding")
            rows.insert(1, "request", keys)
            rows.to_csv(file, index=False)
        card = packet / "task.json"
        public = json.loads(card.read_bytes())
        public.update(
            metric="ndcg",
            k=spec["k"],
            direction="maximize",
            output=["token", "score"],
            query_columns=names,
            aggregation="Mean per query, then equal weight per unit",
            gains="Linear. Average tied ranks including the cutoff.",
        )
        card.write_bytes(encode(public))
        meta.update(
            schema="ranking-1",
            spec=spec,
            code=sha(__file__),
            row_code=meta["code"],
            held_requests=q[masks].nunique(),
            fit_requests=q[~masks].nunique(),
            files={name: sha(base / name) for name in meta["files"]},
        )
        (base / "case.json").unlink()
        pin = save(base / "ranking.json", meta)
        base.rename(root)
    return pin


def verify(root, expected):
    root = Path(root)
    names = {"packet/train.csv", "packet/query.csv", "packet/task.json", "answers.csv"}
    paths = list(root.rglob("*"))
    if (
        root.is_symlink()
        or any(
            p.is_symlink() or (not p.is_file() and p != root / "packet") for p in paths
        )
        or {p.relative_to(root).as_posix() for p in paths}
        != names | {"packet", "ranking.json"}
    ):
        raise ValueError("Unexpected ranking packet contents")
    meta = load(root / "ranking.json", expected)
    if (
        meta["schema"] != "ranking-1"
        or meta["code"] != sha(__file__)
        or meta["row_code"] != sha(exam.__file__)
        or set(meta["files"]) != names
        or any(sha(root / k) != v for k, v in meta["files"].items())
    ):
        raise ValueError("Changed ranking input or evaluator")
    return meta


def panel(cases):
    """One receipt across frozen numerical and ranking families."""
    seen = set()
    pins = []
    for root, pin in cases:
        check = verify if (Path(root) / "ranking.json").exists() else exam.verify
        spec = check(root, pin)["spec"]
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
    """Use only on the judge after all arms have locked predictions."""
    root = Path(root)
    meta = verify(root, expected)
    truth = pd.read_csv(
        root / "answers.csv", dtype=str, keep_default_na=False
    ).set_index("token")
    scores = {}
    try:
        with Path(predictions).open(encoding="utf-8", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            if next(rows, None) != ["token", "score"]:
                raise ValueError("Expected token,score")
            for token, value in rows:
                if token not in truth.index or token in scores:
                    raise ValueError("Unknown or duplicate token")
                scores[token] = float(value)
    except csv.Error as exc:
        raise ValueError("Invalid prediction CSV") from exc
    if len(scores) != len(truth):
        raise ValueError("Missing predictions")
    truth["score"] = pd.Series(scores)
    k = meta["spec"]["k"]
    units = {}
    for _, g in truth.groupby("request"):
        units.setdefault(g.unit.iloc[0], []).append(ndcg(g.answer, g.score, k))
    means = [math.fsum(v) / len(v) for v in units.values()]
    return dict(
        case=expected,
        metric="ndcg",
        k=k,
        score=math.fsum(means) / len(means),
        units=len(means),
        queries=meta["held_requests"],
        rows=len(truth),
    )
