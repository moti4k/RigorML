"""Read a minimal projection of a local project, excluding goals, data, paths and source queries."""

from functools import lru_cache
import json

from ..auto.seal import load, sha


@lru_cache(maxsize=1)
def curated():
    from ..methods import cards

    return {row["id"]: row["title"] for row in cards()}


STAGES = dict(
    prepare="Preparing",
    fit="Train",
    check="Validation",
    predict="Predicting",
    search="Screening",
    frozen="Frozen",
    replay="Replaying",
    audit="Grading",
    report="Reporting",
    complete="Reporting",
)


def inspect_run(root, cfg, result):
    progress = root / "progress.json"
    if not progress.exists():
        return
    status = json.loads(progress.read_bytes())
    summary = dict(session=int(status["session"]))
    result.update(stage=STAGES[status["stage"]], project=summary, split=cfg["contract"]["split"])
    if not (root / "complete.json").exists():
        return
    sealed = json.loads((root / "complete.json").read_bytes())
    choice = load(root / "choice.json", sealed["receipt"])
    report = load(root / "summary.json", sealed["summary.json"])
    if (
        report["receipt"] != sealed["receipt"]
        or cfg != choice["card"]
        or sha(root / "report.md") != sealed["report.md"]
    ):
        raise ValueError("Inconsistent project report")
    summary["sources"] = [
        dict(id=v["id"], title=curated()[v["id"]]) for v in report["sources"] if v["id"] in curated()
    ]
    if cfg["domain"] == "market":
        audit = report["audit"]
        if sha(root / "actions.npz") != choice["actions"]:
            raise ValueError("Forecasts changed")
        rows = []
        for k, r in audit["scores"].items():
            dev = choice["detail"]["development"][k]
            rows.append(
                dict(
                    rule=k,
                    check=float(dev["net_bps"]),
                    check_actions=int(dev["actions"]),
                    actions=int(r["actions"]),
                    unknown=int(r["unresolved"]),
                    net=float(r["net_bps"]),
                    late=float(r["late_net_bps"]),
                    stress=float(r["stress_fee_bps"]),
                )
            )
        summary.update(
            rows=rows,
            score=float(report["score"]),
            matched=int(audit["matched"]),
            unknown=int(audit["history"] - audit["matched"]),
            scheduled=int(audit["scheduled"]),
            absent=int(audit["scheduled"] - audit["history"]),
            supported=choice["supported"],
        )
        result.update(
            selected=float(choice["check"]), choice=choice["selected"], elapsed=float(report["seconds"])
        )
    elif (
        result.get("receipt") != choice["arena"]
        or result.get("audit") is None
        or json.loads((root / "arena/audit.json").read_bytes()) != report["audit"]
    ):
        raise ValueError("Incomplete project audit")
    result.update(stage="Audited", receipt=sealed["receipt"])
