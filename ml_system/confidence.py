"""Top-label calibration and a paired log-loss breakdown for already graded forecasts."""

import numpy as np


def profile(y, labels, probabilities):
    y, labels, p = map(np.asarray, (y, labels, probabilities))
    if (y.ndim != 1 or not len(y) or labels.ndim != 1 or len(labels) < 2
            or not np.array_equal(np.unique(labels), labels)
            or not np.isin(y, labels).all() or p.shape != (len(y), len(labels))
            or p.dtype.kind != "f" or not np.isfinite(p).all()
            or np.any(p < 0.) or np.any(p > 1+1e-12)
            or not np.allclose(p.sum(1), 1., atol=1e-7, rtol=0)):
        raise ValueError("Invalid aligned class probabilities or label order")
    chosen = labels[p.argmax(1)]
    correct = chosen == y
    confidence = p.max(1)
    true = p[np.arange(len(y)), np.searchsorted(labels, y)]
    eps = np.finfo(p.dtype).eps
    losses = -np.log(np.clip(true, eps, 1-eps))
    # Fix all bin edges before evaluation. Include confidence 1 in the last bin.
    bucket = np.minimum((confidence * 10).astype(int), 9)
    bins = []
    for i in np.unique(bucket):
        group = bucket == i
        bins.append(dict(lower=int(i)/10, upper=(int(i)+1)/10, rows=int(group.sum()),
                         confidence=float(confidence[group].mean()), accuracy=float(correct[group].mean())))
    ece = sum(b["rows"] * abs(b["accuracy"] - b["confidence"]) for b in bins) / len(y)
    result = dict(accuracy=float(correct.mean()), mean_confidence=float(confidence.mean()),
                  confidence_gap=float(confidence.mean() - correct.mean()), ece10=ece,
                  high_confidence_rows=int((confidence >= .9).sum()),
                  high_confidence_errors=int(((confidence >= .9) & ~correct).sum()),
                  brier_sum=float(np.mean(np.square(p).sum(1) + 1 - 2*true)),
                  log_loss=float(losses.mean()), bins=bins)
    return result, losses, chosen


def compare(y, labels, current, previous, reference):
    """Both strata use the original top class, including when a policy has a separate F1 cut."""
    y = np.asarray(y)
    before, base_loss, base_choice = profile(y, labels, previous)
    after, loss, choice = profile(y, labels, current)
    correct = base_choice == y
    reduction = base_loss-loss
    strata = {}
    for key, mask in (("correct", correct), ("wrong", ~correct)):
        strata[key] = dict(rows=int(mask.sum()), gain_contribution=float(reduction[mask].sum()/len(y)),
                           mean_gain=float(reduction[mask].mean()) if mask.any() else None)
    if not np.isclose(sum(row["gain_contribution"] for row in strata.values()),
                      before["log_loss"] - after["log_loss"], rtol=0, atol=1e-6):
        raise ValueError("Inconsistent log loss decomposition")
    return dict(reference=reference, scope="held top class before any operating threshold",
                changed_top_class=int((base_choice != choice).sum()),
                previous=before, selected=after, log_loss_gain=before["log_loss"]-after["log_loss"],
                by_reference_correctness=strata)
