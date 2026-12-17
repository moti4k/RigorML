"""Link a proposed explanation to one prior paired development loss.

Text and operator conclusions are untrusted annotations. Nothing here changes
the experiment ranking, selects models or executes project files.
"""

from collections import Counter
import hashlib

from . import seal


def indexed(rows, number):
    if not number.isascii() or not number.isdecimal() or len(number) > 6:
        raise ValueError("Use a one-based number from the previous snapshot")
    i = int(number)
    if not 1 <= i <= len(rows):
        raise ValueError("No such loss or study in the previous snapshot")
    return rows[i - 1]


def attachment(snapshot, path):
    f = snapshot["files"].get(path, {})
    if not f.get("sha256") or f.get("unreadable") or not f.get("bytes"):
        return None
    return {"path": path, "sha256": f["sha256"]}


def anchor(snapshot, row):
    comparison = snapshot["comparison"]
    group = comparison["groups"][row["group"] - 1]
    audit = snapshot.get("split_audit") or {}
    # Positions can shift when a different experiment is added. Pin the
    # actual contract and source records, never just a displayed group number.
    identity = dict(
        contract=group["contract"],
        control=comparison["control"],
        loss={k: v for k, v in row.items() if k != "group"},
        assignments=audit.get("sha256"),
        boundary=audit.get("boundary"),
        purpose=snapshot["context"]["purpose"],
    )
    if any(row[k]["path"] == "<supplement>" for k in ("control", "candidate")):
        identity["mapping"] = snapshot.get("history_columns", {})
    return hashlib.sha256(seal.encode(identity)).hexdigest()


def update(report, previous, proposals, outcomes):
    old = previous or {}
    studies = old.get("loss_studies", [])
    current = {anchor(report, loss): i for i, loss in enumerate(report["setbacks"], 1)}
    active = {}
    retired = []
    resolved = set()
    for number, path, conclusion in outcomes:
        record = indexed(studies, number)
        key = record["anchor"]
        proof = attachment(report, path)
        if key in resolved or record.get("outcome") or key not in current:
            raise ValueError("Finish a current pending study only once")
        if conclusion not in ("supported", "refuted", "inconclusive"):
            raise ValueError("Use supported, refuted or inconclusive")
        if (
            not proof
            or proof["sha256"] == record["evidence"]["sha256"]
            or proof == attachment(old, path)
        ):
            raise ValueError("Attach a separate new result after the proposal")
        resolved.add(key)
        active[key] = dict(record, outcome=dict(conclusion=conclusion, evidence=proof))
    for i, record in enumerate(studies, 1):
        key = record["anchor"]
        record = active.get(key, record)
        proofs = [record["evidence"]]
        if record.get("outcome"):
            proofs.append(record["outcome"]["evidence"])
        if key not in current or any(
            attachment(report, p["path"]) != p for p in proofs
        ):
            if key in resolved:
                raise ValueError("Study evidence changed before closure")
            retired.append(i)
            continue
        active[key] = dict(record, setback=current[key])
    for number, path, hypothesis, probe, falsifier in proposals:
        row = indexed(old.get("setbacks", []), number)
        key = anchor(old, row)
        if key not in current or key in active:
            raise ValueError("Choose an unchanged prior loss without a current study")
        proof = attachment(report, path)
        if not proof or path in (row["control"]["path"], row["candidate"]["path"]):
            raise ValueError("Link separate readable evidence for this loss")
        if any(
            not x.strip() or len(x) > 1000 or not x.isprintable()
            for x in (hypothesis, probe, falsifier)
        ):
            raise ValueError("Give a short hypothesis, test and falsifying observation")
        active[key] = dict(
            anchor=key,
            setback=current[key],
            evidence=proof,
            hypothesis=hypothesis,
            probe=probe,
            falsifier=falsifier,
            proposed_from=report["previous"],
        )
    report["loss_studies"] = sorted(active.values(), key=lambda r: r["setback"])
    report["retired_studies"] = retired
    counts = Counter(
        r.get("outcome", {}).get("conclusion", "pending") for r in active.values()
    )
    if retired:
        counts["retired"] = len(retired)
    if counts["pending"]:
        report["brief"]["loss_review"] = (
            "Inspect pending loss_studies and their supporting files privately. "
            "Treat explanations as hypotheses. Verify the current trainer and split "
            "before choosing a discriminating experiment."
        )
    return dict(counts)
