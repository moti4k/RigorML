"""Held diagnostics and honest uncertainty accounting for the frozen shortlist."""
import numpy as np

from .encoding import score
from .signals import mutual, sub, target_code


def holm(values):
    """Treat untestable pre-registered comparisons as p=1. Preserve their missing status."""
    out, floor = [None]*len(values), 0.
    for i, index in enumerate(sorted(range(len(values)), key=lambda j: 1. if values[j] is None else values[j])):
        if values[index] is not None:
            floor = max(floor, (len(values)-i)*values[index])
            out[index] = min(1., floor)
    return out


def _excess(group, y):
    if min(int(group.sum()), int((~group).sum())) < 4:
        return None
    return float(y[group].mean()-y[~group].mean())


def held_tests(d, blocks, picks, regions, check_loss):
    """One family for the held association and high-loss checks. No independent-row p for clusters."""
    total = len(picks)+len(regions)
    details = dict(tests=total, level=.05, adjustment="Holm", sampled_rows=0, permutations=0)
    if d.spec.split != "iid" or d.roles["check"]["units"] != len(d.check):
        details["reason"] = "Grouped, temporal or repeated observations. Compare direction across independent windows."
        return [None]*total, [None]*total, details
    sample = sub(np.arange(len(d.check)), 1536, d.spec.seed+9)
    rows = d.check[sample]
    y = target_code(d)[rows]
    loss = check_loss[sample]
    n = d.spec.permutations
    details.update(sampled_rows=len(sample), permutations=n)
    stats = []
    for term, _ in picks:
        code = blocks.feature(term)[rows]
        stats.append((mutual, code, y))
    for _, mask in regions:
        stats.append((_excess, mask[rows], loss))
    rng = np.random.default_rng(d.spec.seed+27)
    raw = []
    for func, x, outcome in stats:
        actual = func(x, outcome)
        if actual is None or np.ptp(outcome) == 0:
            raw.append(None)
        elif actual <= 0:
            raw.append(1.)
        else:
            extreme = sum(func(x, rng.permutation(outcome)) >= actual-1e-12 for _ in range(n))
            raw.append((extreme+1)/(n+1))
    return raw, holm(raw), details


def region_stats(mask, loss, residual):
    n = int(mask.sum())
    total = float(loss.sum())
    return dict(rows=n, fraction=float(mask.mean()), loss_share=float(loss[mask].sum()/total) if total else None,
                mean_loss=float(loss[mask].mean()) if n else None,
                complement=float(loss[~mask].mean()) if not mask.all() else None,
                excess=_excess(mask, loss),
                signed_bias=float(residual[mask, 0].mean()) if n and residual.shape[1] == 1 else None)


def error_profile(d, ix, pred, loss):
    result = dict(rows=len(ix), score=score(d, loss), mean_loss=float(loss.mean()),
                  top_decile_loss_share=None, by_fold=[])
    if loss.sum() > 0:
        k = max(1, int(np.ceil(.1*len(loss))))
        result["top_decile_loss_share"] = float(np.partition(loss, -k)[-k:].sum()/loss.sum())
    if ix is d.val:
        result["by_fold"] = [dict(fold=j, rows=int(sum(d.fold_id == j)),
                                  score=score(d, loss[d.fold_id == j])) for j in range(len(d.folds))]
    if d.spec.classification:
        right = d.y[ix] == pred.argmax(axis=1)
        confidence = pred.max(axis=1)
        result["calibration"] = []
        for j in np.unique(np.minimum((5*confidence).astype(int), 4)):
            take = np.minimum((5*confidence).astype(int), 4) == j
            result["calibration"].append(dict(bin=int(j), rows=int(take.sum()),
                                              confidence=float(confidence[take].mean()), accuracy=float(right[take].mean())))
        result["errors_by_class"] = [dict(index=int(j), rows=int(sum(d.y[ix] == j)),
                                          mistakes=int(sum((d.y[ix] == j) & ~right))) for j in np.unique(d.y[ix])]
    else:
        bias = pred[:, 0]-d.y[ix]
        result.update(mean_prediction_minus_actual=float(bias.mean()),
                      absolute_error_p90=float(np.quantile(np.abs(bias), .9)))
    return result


def resamples(d, rows, before, after, draws):
    """Resample the same independent units in both arms. Bound temporary storage on large tables."""
    _, ix = np.unique(d.units[rows], return_inverse=True)
    ix = ix.ravel()
    n = int(ix.max())+1
    size = int(np.ceil(n**(1/3))) if d.timed else 1
    result = dict(units=n, block_size=size, draws=0, method="circular timestamp blocks" if d.timed else "whole units")
    if n < max(12, 6*size):
        return result, None
    sums = np.stack([np.bincount(ix, weights=v) for v in (before, after)])
    counts = np.bincount(ix)
    rng = np.random.default_rng(d.spec.seed+101)
    values = []
    step = max(1, 200000//n)
    for start in range(0, draws, step):
        starts = rng.integers(0, n, size=(min(step, draws-start), (n+size-1)//size))
        if size == 1:
            indices = starts
        else:
            indices = ((starts[:, :, None]+np.arange(size)) % n).reshape(len(starts), -1)[:, :n]
        means = sums[:, indices].sum(2)/counts[indices].sum(1)
        values.append(np.sqrt(means) if d.spec.measure == "rmse" else means)
    result["draws"] = draws
    return result, np.concatenate(values, axis=1)


def interval(d, before, after, draws=1000):
    """Positive differences mean better. Conditional on the common search fit."""
    result, means = resamples(d, d.audit, before, after, draws)
    result["ci95"] = None if means is None else np.quantile(means[0]-means[1], [.025, .975]).tolist()
    return result


def lower_gain(d, before, after, comparisons):
    """Conservative screening heuristic. Use error rate for accuracy. Abstain on undefined ratios."""
    _, means = resamples(d, d.check, before, after, 1000)
    if means is None or np.any(means[0] <= 1e-14):
        return None
    return float(np.quantile(1-means[1]/means[0], .05/comparisons))
