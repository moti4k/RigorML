"""One sealed batch of original forecasts against the actual development incumbent."""

from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd

from ..arena.discovery import signature
from . import open_search
from .seal import encode, load, save, sha


def verify(root, state):
    ref = state["native"]
    if (root / "native" / "batch.json").read_bytes() != encode(ref):
        raise ValueError("Changed native batch")
    row = load(root / "native" / "choice.json", ref["receipt"])
    if row["selected"] != ref["selected"] or row["forecasts"] != sha(
        root / "native" / "predictions.npz"
    ):
        raise ValueError("Changed native comparison")
    return row


def entries(root, state):
    folder = root / "native"
    return [
        ("incumbent", folder / "origin.json", folder / "incumbent.csv"),
        *[(k, Path(code), Path(csv)) for k, code, csv in state["native"]["entries"]],
    ]


def pin(root, job, s, rows):
    """Deduct review time including waiting. Reject late proposals before consuming audit labels."""
    if (
        s["status"] != "review"
        or "review_started" not in s
        or "review_ended" in s
        or not 1 <= len(rows) <= job["native_trials"]
        or any(a["stage"] == "audit" for a in s["attempts"])
    ):
        raise ValueError(
            "Submit all original proposals once in the reserved review window"
        )
    card = load(Path(job["card"]), job["inputs"]["card"])
    data = Path(job["data"])
    until = min(
        job["deadline"] - job["reserve_seconds"],
        s["review_started"] + card["seconds"] - s["search_seconds"],
    )
    if time.time() >= until:
        raise ValueError(
            "Review time used. Finish without entries to retain the incumbent."
        )
    base = s["decision"]
    run = root / s["completed"][base["stage"]]["directory"] / "run"
    choice = load(run / "choice.json", base["receipt"])
    detail = load(run / "arena/decision.json", choice["arena"])
    d = open_search.design(data, card)
    preds = np.load(run / "arena/selected.npy", allow_pickle=False)
    n = len(d.check)
    with np.load(run / "arena/forecasts.npz", allow_pickle=False) as archive:
        if signature(preds[:n]) != detail["decision"]["check_signatures"][
            "selected"
        ] or not np.array_equal(preds[n:], archive["selected"]):
            raise ValueError("Incumbent alignment failed")
    supplied = [
        [k, str(Path(src).resolve(strict=True)), str(Path(csv).resolve(strict=True))]
        for k, src, csv in rows
    ]
    if any(len(k) > 80 for k, _, _ in supplied):
        raise ValueError("Use a short identifier for each entry")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "batch"
        origin = Path(tmp) / "origin.json"
        forecast = Path(tmp) / "incumbent.csv"
        save(origin, base)
        df = pd.DataFrame(preds, columns=open_search.fields(d))
        df.insert(0, "token", open_search.tokens(d))
        df.to_csv(forecast, index=False)
        incoming = [("incumbent", origin, forecast), *supplied]
        budget = dict(card, seconds=until - time.time(), trials=len(incoming))
        receipt = open_search.freeze(folder, data, budget, incoming, "incumbent", False)
        row = load(folder / "choice.json", receipt)
        if row["data"] != job["inputs"]["data"] or not np.isclose(
            row["check"]["incumbent"]["score"], base["check"], rtol=1e-8, atol=1e-10
        ):
            raise ValueError("Incumbent or input differs")
        origin.rename(folder / origin.name)
        forecast.rename(folder / forecast.name)
        if time.time() >= until:
            raise TimeoutError("Keep the original choice. Audit remains closed.")
        s["native"] = dict(receipt=receipt, selected=row["selected"], entries=supplied)
        # Directory rename commits the choice even if the caller dies before updating status.
        save(folder / "batch.json", s["native"])
        folder.rename(root / "native")


def audit(root, s, job, card, folder):
    row = verify(root, s)
    key = s["native"]["receipt"]
    report = open_search.audit(
        root / "native", Path(job["data"]), key, entries(root, s)
    )
    name = report["selected"]
    score = report["scores"][name]
    metric = report["metric"]
    selected = s["decision"]["selected"] if name == "incumbent" else name
    body = [
        "# Original method comparison",
        "",
        f"Selected **{selected}**. Frozen incumbent was **{s['decision']['selected']}**.",
        f"Held {metric} **{score:.8g}** against {report['scores']['incumbent']:.8g}.",
        "",
        "Only the frozen choice against the incumbent is primary. External forecasts were hashed and replayed. Their training was not independently repeated.",
        "",
        "[Decision](../native/choice.json) · [Paired results](../native/audit.json)",
        "",
    ]
    (folder / "report.md").write_text("\n".join(body), encoding="utf-8")
    save(folder / "comparison.json", report)
    return dict(
        receipt=key,
        selected=selected,
        score=score,
        metric=metric,
        check=row["check"][name]["score"],
        report_sha256=sha(folder / "report.md"),
    )
