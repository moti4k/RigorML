"""Private, read-only projection of a pinned 'auto continue' snapshot."""

from collections import Counter
import hashlib
import json
import math
import re

from .study import digest


LIMIT = 16 * 1024**2
METRICS = {
    "accuracy",
    "balanced_accuracy",
    "f1",
    "rmse",
    "mae",
    "mse",
    "log_loss",
    "logloss",
    "net_bps",
    "ndcg10",
    "auc",
    "roc_auc",
    "loss",
}


def count(n):
    if type(n) is not int or not 0 <= n <= 2**53 - 1:
        raise ValueError("Invalid count")
    return n


def paired(r, dependent=False):
    from ..auto.paired_oof import clears_threshold

    if r is None:
        return None
    n, b, w, folds, negative = (
        count(r[key]) for key in ("n", "better", "worse", "folds", "negative_folds")
    )
    if b + w > n or not 2 <= folds <= n or negative > min(folds, w):
        raise ValueError("Invalid paired outcomes")
    a, z = (r[key] for key in ("before", "after"))
    if not all(type(v) in (float, int) and 0 <= v <= 1 for v in (a, z)):
        raise ValueError("Invalid accuracy")
    before, after = round(a * n), round(z * n)
    if (
        a != before / n
        or z != after / n
        or before < w
        or before + b > n
        or after - before != b - w
    ):
        raise ValueError("Mismatched paired counts")
    delta = (b - w) / n
    se = math.sqrt((n * (b + w) - (b - w) ** 2) / (n * n * (n - 1)))
    ok = not dependent and clears_threshold(b, w)
    expected = "confirm_on_fresh_units" if ok else "keep_control"
    if dependent:
        se = None
        expected = "verify_blocks"
    if r["delta"] != delta or r["standard_error"] != se or r["next"] != expected:
        raise ValueError("Inconsistent recommendation")
    return dict(
        n=n,
        better=b,
        worse=w,
        before=a,
        after=z,
        gain=delta,
        se=se,
        folds=folds,
        negative=negative,
        confirm=ok,
    )


def project(data, receipt, names, current):
    from ..auto.continuation import contrast, diagnose

    if data["schema"] != "rigorml.continue/1":
        raise ValueError("Unsupported history")
    context = data["context"]
    trials = data["trials"]
    if len(trials) > 20000 or len(data["files"]) > 4000:
        raise ValueError("History too large")
    for row in trials:
        if "score" in row and (
            type(row["score"]) not in (int, float) or not math.isfinite(row["score"])
        ):
            raise ValueError("Invalid trial score")
    split = data.get("split_audit")
    boundary = None
    if split is not None:
        from ..auto.split_audit import BOUNDARIES, blocked_comparison

        digest(split["sha256"])
        name = split["boundary"]
        if name not in BOUNDARIES or context["split_id"] != split["split_id"]:
            raise ValueError("Invalid split context")
        counts = split["counts"]
        boundary = dict(
            kind=name,
            folds=count(split["folds"]),
            violations=count(split["violations"]),
            reused=count(counts["reused_units"]),
            groups=count(counts["seen_group_rows"]) if name != "forward" else None,
            late=count(counts["late_fit_labels"]) if name != "grouped" else None,
        )
        if "preprocess_dev_rows" in counts:
            boundary["preprocessing"] = count(counts["preprocess_dev_rows"])
            if name != "grouped":
                boundary["features"] = count(counts["late_feature_units"])
        if (
            not boundary["folds"]
            or boundary["violations"] > boundary["folds"]
            or bool(boundary["violations"])
            != any((boundary["reused"], boundary["groups"], boundary["late"],
                    boundary.get("features"), boundary.get("preprocessing")))
        ):
            raise ValueError("Invalid split counts")
    if boundary and boundary["violations"]:
        if data.get("paired_oof"):
            raise ValueError("Unusable paired results")
        cmp = blocked_comparison(trials, context["control"])
        cmp["setbacks"] = []
    else:
        cmp = contrast(
            trials,
            context["control"],
            context["metric"],
            context.get("split_id"),
            include_scores=True,
            include_setbacks="setbacks" in data,
        )
    if cmp.pop("setbacks", None) != data.get("setbacks"):
        raise ValueError("Inconsistent setback locations")

    def label(name):
        return (
            name
            if names and isinstance(name, str) and re.fullmatch(r"[\w.+@-]{1,96}", name)
            else None
        )

    rows = []
    total = 0
    for i, group in enumerate(cmp["groups"], 1):
        m = group["contract"]["metric"]
        for pair in group["comparisons"]:
            scores = pair.pop("scores", None)
            if scores and not all(math.isfinite(v) for v in scores.values()):
                raise ValueError("Invalid comparison")
            total += 1
            if len(rows) < 50:
                rows.append(
                    dict(
                        group=i,
                        scores=scores,
                        higher=group["contract"]["direction"] == "max",
                        method=label(pair["method"]),
                        metric=m if m in METRICS else None,
                        **{
                            k: count(pair[k])
                            for k in ("matched", "unmatched", "wins", "ties", "losses")
                        },
                    )
                )
    if cmp != data["comparison"]:
        raise ValueError("Inconsistent comparisons")
    reviewed = set()
    for note in data.get("reviewed", []):
        for key in ("path", "evidence"):
            if digest(note[key + "_hash"]) != data["files"][note[key]].get("sha256"):
                raise ValueError("Stale investigation")
        reviewed.add((note["kind"], note["path"]))
    findings = diagnose(data)
    if findings != data["inspect"]:
        raise ValueError("Inconsistent finding list")
    pending = Counter()
    for g in findings:
        for site in g["sites"]:
            if (g["kind"], site["path"]) not in reviewed:
                pending[g["kind"]] += 1
    runs = [r for r in data["runs"] if r["kind"] == "choice"]
    verified = {digest(r["receipt"]) for r in runs if r["state"] == "local-match"}
    linked = None
    if current and current.get("receipt"):
        linked = current["receipt"] in verified
    changes = data["changes"]
    oof = paired(data.get("paired_oof"), bool(split and split["dependent"]))
    if oof:
        ids = data["paired_oof"]["context"]
        if (
            context["metric"] != "accuracy"
            or context["control"] != ids["control"]
            or (context.get("split_id") and context["split_id"] != ids["split_id"])
        ):
            raise ValueError("Different OOF context")
        oof["method"] = label(ids["candidate"])
    return dict(
        receipt=receipt,
        linked=linked,
        boundary=boundary,
        files=len(data["files"]),
        trials=len(trials),
        groups=len(cmp["groups"]),
        excluded=sum(cmp["excluded"].values()),
        failed=cmp["excluded"].get("failed_or_interrupted", 0),
        changes={k: len(changes[k]) for k in ("added", "changed", "removed")}
        if changes is not None
        else None,
        matched_runs=len(verified),
        inconsistent=sum(r["state"] == "inconsistent" for r in runs),
        unchecked=sum(r["state"] == "unconfirmed" for r in runs),
        pending=dict(pending),
        reviewed=len(reviewed),
        control=label(context["control"]),
        pairs=rows,
        total=total,
        oof=oof,
        partial=sum(count(v) for k, v in data["skipped"].items() if k != "excluded"),
    )


def snapshot(attachment, current=None):
    if attachment is None:
        return None
    path, receipt, names = attachment
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
            raise ValueError("Invalid attachment")
        with path.open("rb") as f:
            raw = f.read(LIMIT + 1)
        if len(raw) > LIMIT or hashlib.sha256(raw).hexdigest() != digest(receipt):
            raise ValueError("Changed attachment")
        return project(json.loads(raw), receipt, names, current)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RecursionError,
        OverflowError,
        IndexError,
    ):
        return {"error": True}
