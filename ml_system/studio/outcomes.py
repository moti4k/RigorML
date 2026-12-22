"""One interpretation of a completed held comparison for the CLI and Studio."""

import math

MAXIMIZE = {"accuracy", "ndcg10", "net_bps"}
MINIMIZE = {"log_loss", "rmse", "mae", "brier"}


def interval(pair):
    bounds = pair.get("ci95")
    if bounds is None:
        return []
    if (
        not isinstance(bounds, list)
        or len(bounds) != 2
        or any(type(v) not in (float, int) or not math.isfinite(v) for v in bounds)
        or bounds[0] > bounds[1]
    ):
        raise ValueError("Invalid paired interval")
    return bounds


def summarize(view):
    """Keep the original choice. A held result cannot authorize model reselection."""
    metric = view["metric"]
    if metric not in MAXIMIZE | MINIMIZE:
        raise ValueError("Unknown metric direction")
    maximize = metric in MAXIMIZE
    delta = (view["score"] - view["baseline"]) * (1 if maximize else -1)
    if not math.isfinite(delta):
        raise ValueError("Invalid score change")
    model = view["candidates"][view["pick"]]["name"]
    bounds = view.get("interval", [])
    if view["domain"] == "market":
        chosen = next(
            (x for x in view["candidates"][view["pick"]]["rules"] if x["id"] == model), None
        )
        if not chosen:
            raise ValueError("Missing selected strategy")
        checks = chosen["audit"]
        if model == "flat":
            verdict = "no_trade"
        elif not checks["actions"] or checks["unresolved"] or view["matched"] < view["scheduled"]:
            verdict = "incomplete"
        elif min(checks[k] for k in ("net_bps", "late_net_bps", "stress_fee_bps")) <= 0:
            verdict = "fragile"
        else:
            verdict = "simulation_only"
    elif view.get("unchanged"):
        if delta != 0:
            raise ValueError("An unchanged forecast cannot have different scores")
        verdict = "unchanged"
    elif delta == 0:
        verdict = "tie"
    elif not bounds:
        verdict = "no_interval"
    elif delta > 0 and bounds[0] > 0:
        verdict = "positive"
    elif delta < 0 and bounds[1] < 0:
        verdict = "negative"
    else:
        verdict = "uncertain"
    return dict(
        model=model,
        direction="max" if maximize else "min",
        gain=delta or 0.0,
        verdict=verdict,
        reference=view["reference"],
    )


def result(root, expected=None):
    from . import study

    view = study.snapshot(root)
    if not view or view.get("error") or not view.get("request"):
        raise ValueError(
            "Study unavailable or inconsistent. Check the original files and receipts."
        )
    if expected is not None and study.digest(expected) != view["request"]:
        raise ValueError("Unexpected study request")
    data = dict(request=view["request"], status=view["status"], next=view.get("next"))
    if view["status"] != "complete":
        return data
    data.update(
        view["outcome"],
        metric=view["metric"],
        split=view["split"],
        domain=view["domain"],
        development=view["candidates"][view["pick"]]["check"],
        held=view["score"],
        baseline=view["baseline"],
        ci95=view.get("interval") or None,
        report=view["report"],
        decision=view["receipt"],
        report_file=view["folder"] + "/report.md",
    )
    if view["domain"] == "market":
        data["stress"] = next(
            r["audit"]
            for r in view["candidates"][view["pick"]]["rules"]
            if r["id"] == data["model"]
        )
        data.update(matched=view["matched"], scheduled=view["scheduled"])
    return data
