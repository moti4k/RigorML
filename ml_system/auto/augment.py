"""Paired source tests on a common time grid. Models cannot select their evaluation rows."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def align(decisions, events, receipts, *, max_age, lag=0):
    """Match one stream of snapshots by publication and event clocks in integer ticks.

    -1 denotes no usable observation. Use a separate call per instrument or entity.
    A late message for an older event cannot overwrite a more recent event.
    """
    t, e, r = (np.asarray(x) for x in (decisions, events, receipts))
    if (
        any(x.ndim != 1 or x.dtype.kind != "i" for x in (t, e, r))
        or len(e) != len(r)
        or any(np.any(x < 0) for x in (t, e, r))
        or any(type(x) is not int or not 0 <= x < 2**63 for x in (max_age, lag))
        or np.any(r < e)
    ):
        raise ValueError("Provide nonnegative integer clocks in the same units, event <= receipt")
    out = np.full(len(t), -1, dtype=np.int64)
    if not len(r):
        return out
    order = np.lexsort((e, r))
    if np.any((np.diff(e[order]) == 0) & (np.diff(r[order]) == 0)):
        raise ValueError("Resolve simultaneous conflicting records before joining")
    latest = np.maximum.accumulate(e[order])
    # Keep revisions of the current event, including a revision on a later receipt.
    prefix = np.maximum.accumulate(np.where(e[order] == latest, np.arange(len(order)), -1))
    available = np.searchsorted(r[order], t.astype(np.int64) - lag, side="right") - 1
    found = np.flatnonzero(available >= 0)
    candidates = order[prefix[available[found]]]
    valid = t[found] - e[candidates] <= max_age
    out[found[valid]] = candidates[valid]
    return out


def predict(base, additions, train, response, query, *, alpha=10.0):
    """Return one prediction per query for every fixed candidate. Only fit labels enter."""
    train = np.asarray(train)
    query = np.asarray(query)
    y = np.asarray(response, dtype=float)
    x = np.asarray(base, dtype=float)
    if (
        x.ndim != 2
        or not x.shape[1]
        or "local" in additions
        or any(
            a.ndim != 1
            or not len(a)
            or a.dtype.kind != "i"
            or np.any(a < 0)
            or np.any(a >= len(x))
            or np.any(np.diff(a) <= 0)
            for a in (train, query)
        )
        or train[-1] >= query[0]
        or y.shape != train.shape
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected finite fit labels only and strictly later queries")
    bank = {}
    with threadpool_limits(1):
        for key in ["local", *additions]:
            features = x if key == "local" else np.column_stack((x, additions[key]))
            if np.isinf(features).any():
                raise ValueError("Replace inaccessible measurements with NaN")
            model = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
                Ridge(alpha=alpha, solver="cholesky"),
            )
            model.fit(features[train], y)
            bank[key] = model.predict(features[query])
    return bank


def paired(control, candidate, *, block, draws=5000, seed=2701, comparisons=1):
    """Joint circular block bootstrap. Inputs are aligned squared errors, time by entity."""
    a, b = (np.asarray(x, dtype=float) for x in (control, candidate))
    if (
        a.ndim != 2
        or a.shape != b.shape
        or not np.array_equal(np.isnan(a), np.isnan(b))
        or any(type(n) is not int or n < 1 for n in (block, draws, comparisons))
        or len(a) < 4 * block
        or draws > 100000
        or draws < 100
        or any(np.isinf(x).any() or np.any(x < 0) for x in (a, b))
    ):
        raise ValueError("Match clocks and valid outcomes, and supply at least four blocks")
    mass = np.column_stack([np.nansum(a, axis=1), np.nansum(b, axis=1), np.isfinite(a).sum(axis=1)])
    total = mass.sum(axis=0)
    if not total[2]:
        raise ValueError("No common outcomes")

    def delta(m):
        return np.sqrt(m[..., 0] / m[..., 2]) - np.sqrt(m[..., 1] / m[..., 2])

    n = len(mass)
    whole, rem = divmod(n, block)
    rng = np.random.default_rng(seed)
    sums = np.vstack((np.zeros(3), np.cumsum(np.vstack((mass, mass[:block])), axis=0)))
    batch = max(1, min(250, 200000 // whole))
    values = []
    for i in range(0, draws, batch):
        ids = rng.integers(n, size=(min(batch, draws - i), whole + 1))
        m = (sums[ids[:, :whole] + block] - sums[ids[:, :whole]]).sum(axis=1)
        if rem:
            m += sums[ids[:, -1] + rem] - sums[ids[:, -1]]
        if (m[:, 2] <= 0).any():
            raise ValueError("Sparse outcomes left an empty resample")
        values.extend(delta(m))
    q = 0.025 / comparisons
    return dict(
        rows=int(total[2]),
        gain=float(delta(total)),
        interval=np.quantile(values, [q, 1 - q]).tolist(),
        block=block,
        draws=draws,
        comparisons=comparisons,
    )
