"""Blend candidate response surfaces by how they extrapolate across groups."""

import numpy as np


_N_MODELS = 6


def _standardize(x, q):
    # Keep moments finite even when input columns use extreme units.
    peak = np.maximum(np.max(np.abs(x), axis=0), np.finfo(float).tiny)
    x = x / peak
    with np.errstate(over='ignore'):
        q = np.clip(q / peak, -20., 20.)
    center = x.mean(axis=0)
    spread = x.std(axis=0)
    use = spread > 1e-14

    def convert(a):
        return np.clip((a[:, use] - center[use]) / spread[use], -10., 10.)

    return convert(x), convert(q)


def _surfaces(x, y, g, q):
    x, q = _standardize(x, q)
    n, d = x.shape
    if not d:
        return np.full((len(q), _N_MODELS), y.mean())

    # Each candidate has a free intercept. A group offset, when included,
    # costs the same as one observation with that amount of residual error.
    memberships = (g[:, None] == np.unique(g)).astype(float)
    counts = memberships.sum(axis=0)
    offsets = memberships.T @ (y - y.mean())
    forecasts = []

    def fit(b, test, penalty):
        center = b.mean(axis=0)
        b = b - center
        gram = b.T @ b
        gram.flat[::gram.shape[0] + 1] += penalty
        rhs = b.T @ (y - y.mean())
        forecasts.append(y.mean() + (test - center) @ np.linalg.solve(gram, rhs))

        # Eliminate centered group indicators from the ridge equations.
        sums = memberships.T @ b
        a = np.diag(counts + 1.) - np.outer(counts, counts) / n
        correction = np.linalg.solve(a, sums).T
        beta = np.linalg.solve(gram - correction @ sums, rhs - correction @ offsets)
        # New groups have a zero offset. Restore the global intercept.
        u = np.linalg.solve(a, offsets - sums @ beta)
        forecasts.append(y.mean() - counts @ u / n + (test - center) @ beta)

    fit(x, q, 1.)
    i, j = np.triu_indices(d, 1)

    def polynomial(z):
        return np.column_stack((z, .5 * z**2, .5 * z[:, i] * z[:, j]))

    fit(polynomial(x), polynomial(q), 1. + d * d / 30.)

    def segmented(z):
        # Five slope changes per axis. The diagonal hinges capture interactions
        # while growing at most linearly outside the observed feature range.
        knots = np.arange(-2, 3) * .75
        bends = np.abs(z[:, :, None] - knots).reshape(len(z), 5 * d)
        left, right = z[:, i], z[:, j]
        return np.column_stack((z, bends, .45 * np.abs(left + right),
                                .45 * np.abs(left - right)))

    fit(segmented(x), segmented(q), 1. + d * d / 25.)
    return np.column_stack(forecasts)


def predict(X, y, groups, query):
    """Predict for previously unseen groups. Only training data determine weights."""
    x = np.asarray(X, dtype=float)
    q = np.asarray(query, dtype=float)
    y = np.asarray(y, dtype=float)
    if np.all(y == y[0]):
        return np.full(len(q), y[0])
    scale = np.max(np.abs(y))
    y = y / scale
    labels = {}
    g = np.array([labels.setdefault(key, len(labels)) for key in groups])

    # Withhold adjacent groups along the strongest between-group shift.
    # This makes the outer folds tests of extrapolation along that axis.
    z, _ = _standardize(x, x[:0])
    if not z.shape[1]:
        return np.full(len(q), y.mean() * scale)
    means = np.array([z[g == k].mean(axis=0) for k in range(len(labels))])
    axis = np.argmax(means.var(axis=0))
    order = np.argsort(means[:, axis], kind='stable')
    errors = np.empty((len(x), _N_MODELS))
    for block in np.array_split(order, min(5, len(order))):
        test = np.isin(g, block)
        errors[test] = _surfaces(x[~test], y[~test], g[~test], x[test]) - y[test, None]

    # Find a convex blend with a small penalty toward equal weights.
    cost = errors.T @ errors
    cost += np.eye(_N_MODELS) * (.002 * np.trace(cost))
    weights = np.full(_N_MODELS, 1. / _N_MODELS)
    step = max(np.linalg.eigvalsh(cost)[-1], 1e-30)
    for _ in range(80):
        w = weights - cost @ weights / step
        threshold = np.max((np.cumsum(np.sort(w)[::-1]) - 1.) / np.arange(1, _N_MODELS + 1))
        weights = np.maximum(w - threshold, 0.)
    forecast = _surfaces(x, y, g, q) @ weights
    with np.errstate(over='ignore'):
        return np.nan_to_num(forecast * scale)
