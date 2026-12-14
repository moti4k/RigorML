"""A paired challenger for independent-row classification. Uses only development predictions."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from .idea_memory import fingerprint, number


def decide(baseline, candidate, fold_delta, margin):
    """Practical gate, not a significance test. Positive differences always favor the challenger."""
    if (len(fold_delta) < 3 or not all(number(x) for x in [baseline, candidate, margin, *fold_delta])
            or margin < 0):
        raise ValueError("Require finite oriented gains, three or more folds and a nonnegative margin")
    return candidate - baseline > margin + 1e-12 and sum(x > 1e-12 for x in fold_delta)*2 > len(fold_delta)


def compare(ids, folds, truth, incumbent, proposal, margin=.005):
    """One unit per row. Both candidates must supply a prediction for every unit."""
    arrays = [np.asarray(col) for col in (ids, folds, truth, incumbent, proposal)]
    if not len(arrays[0]) or any(x.ndim != 1 or len(x) != len(arrays[0]) for x in arrays):
        raise ValueError("Misaligned prediction columns")
    for x in arrays:
        if x.dtype.kind in "iuf":
            if not np.all(np.isfinite(x)):
                raise ValueError("Missing or non-finite value")
        elif x.dtype.kind not in "US" or any(not v.strip() for v in x):
            raise ValueError("Use simple, nonempty unit, label and fold columns")
    units, group, y, a, b = arrays
    classes = np.unique(y)
    if len(set(units)) != len(units) or len(classes) < 2 or not (np.isin(a, classes).all() and np.isin(b, classes).all()):
        raise ValueError("Repeated units or invalid class labels")
    deltas = []
    for fold in np.unique(group):
        m = group == fold
        if len(np.unique(y[m])) != len(classes):
            raise ValueError("Every fold must contain every class")
        deltas.append(float(balanced_accuracy_score(y[m], b[m])-balanced_accuracy_score(y[m], a[m])))
    control, candidate = [float(balanced_accuracy_score(y, t)) for t in (a, b)]
    diff = (b == y).astype(float)-(a == y)
    strata = [diff[y == k] for k in classes]
    if min(map(len, strata)) < 2:
        raise ValueError("Insufficient independent examples")
    half = 1.96*np.sqrt(sum(np.var(g, ddof=1)/len(g) for g in strata))/len(strata)
    return dict(control=control, candidate=candidate, fold_gains=deltas,
                half_width=float(half), margin=margin, replace=decide(control, candidate, deltas, margin),
                split_sha256=fingerprint(sorted(zip(units.tolist(), group.tolist(), y.tolist()))))
