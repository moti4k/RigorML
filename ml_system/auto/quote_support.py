"""Bounds and matched support for binary-contract quote scenarios, without fills."""

import numpy as np


def quote_support(entry_ask, exit_bid, *, entry_size=None, exit_size=None, sizes=()):
    """Rows are fixed intents and columns are scenarios. NaN denotes an unknown leg.

    Inputs are aligned to the chosen side, with prices in [0,1]. Sizes describe
    displayed quantity at those prices. They never imply a fill.
    """

    def matrix(v, price=True):
        a = np.asarray(v)
        if a.ndim != 2 or not a.size or a.dtype.kind not in "iuf":
            raise ValueError("Expected a numeric intent by scenario matrix")
        a = a.astype(float)
        if np.isinf(a).any() or (a < 0).any() or (price and (a > 1).any()):
            raise ValueError("Invalid displayed prices or sizes")
        return a

    buy, sell = matrix(entry_ask), matrix(exit_bid)
    if buy.shape != sell.shape:
        raise ValueError("Supply both legs for each scenario")
    sizes = tuple(sizes)
    if (entry_size is None) != (exit_size is None) or (sizes and entry_size is None):
        raise ValueError("Supply both displayed sizes for quantity checks")

    observed = np.isfinite(buy) & np.isfinite(sell)
    common = observed.all(axis=1)
    gross = sell - buy
    low = np.nan_to_num(sell, nan=0.0) - np.nan_to_num(buy, nan=1.0)
    high = np.nan_to_num(sell, nan=1.0) - np.nan_to_num(buy, nan=0.0)

    def report(mask):
        return {
            "rows": int(mask.sum()),
            "means": gross[mask].mean(axis=0).tolist() if mask.any() else None,
        }

    depth = []
    if entry_size is not None:
        a, b = matrix(entry_size, False), matrix(exit_size, False)
        if buy.shape != a.shape or buy.shape != b.shape:
            raise ValueError("Inconsistent size matrices")
        weakest = np.minimum(a, b).min(axis=1)
        for q in sizes:
            if type(q) not in (int, float) or not 0 < q < 1e100:
                raise ValueError("Invalid quantity")
            depth.append(dict(size=q, **report(common & (weakest >= q))))
    return dict(
        intents=len(buy),
        by_scenario=[
            dict(
                observed=int(m.sum()),
                mean=float(gross[m, j].mean()) if m.any() else None,
                bounds=[float(low[:, j].mean()), float(high[:, j].mean())],
            )
            for j, m in enumerate(observed.T)
        ],
        common=report(common),
        common_by_size=depth,
        execution_demonstrated=False,
    )
