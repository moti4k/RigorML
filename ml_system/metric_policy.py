"""Choose a reproducible challenger by objective, before looking at held performance."""

from .task import CLASSIFICATION, REGRESSION


def challenger(objective, metric):
    key = metric.strip().casefold().replace(" ", "_").replace("-", "_")
    key = {"logloss": "log_loss", "nll": "log_loss", "roc_auc": "auc"}.get(key, key)
    if key not in {"classification": CLASSIFICATION, "regression": REGRESSION}.get(objective, ()):
        return None
    if key == "log_loss":
        strategy = "calibrated"
        explanation = "Test temperature after averaging. Keep the unscaled votes and inspect confident errors."
    else:
        strategy = "resampled"
        explanation = "Average decisions across resampled development units. Check each group or time window."
    if key == "f1":
        explanation = ("Keep the existing cutoff as a control. Report precision and recall on held groups. "
                       "The routed rule lost three of four historical F1 tasks against Codex menu choices.")
    return dict(metric=key, strategy=strategy, control="transfer", fits_for_three_folds=12,
                command=f"python -m rigorml solve RUN --contract TASK.json --csv DATA.csv --strategy {strategy}",
                rationale=explanation, status="hypothesis")

