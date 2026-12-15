"""Evaluate alternate selectors on the same frozen forecasts. No audit labels in selection."""

import numpy as np
from .open_search import select
from ..arena.discovery import masked
from ..arena.models import evaluate


def weights(d, card, bank, draws=512):
    """Fractional votes for the winner on each paired bootstrap of check units."""
    if type(draws) is not int or draws < 1:
        raise ValueError("Invalid number of resamples")
    keys = sorted(bank)
    units, indices = np.unique(d.units[d.check], return_inverse=True)
    n = len(units)
    size = int(np.ceil(n ** (1 / 3))) if d.timed else 1
    if n < max(12, 6 * size):
        raise ValueError("Too few independent check units to average")
    # Count identical forecasts as one voter. Do not select among them by audit behavior.
    groups = []
    for k in keys:
        for g in groups:
            if np.array_equal(bank[k], bank[g[0]]):
                g.append(k)
                break
        else:
            groups.append([k])
    losses = np.array(
        [np.bincount(indices, weights=evaluate(d, card["domain"], d.check, bank[g[0]])) for g in groups]
    )
    rng = np.random.default_rng(d.spec.seed + 811)
    freq = np.zeros(len(groups))
    remaining = draws
    # Distinct draws share the same denominator across candidates. Group totals retain row weights.
    while remaining:
        count = min(remaining, max(1, 200000 // n))
        starts = rng.integers(0, n, size=(count, (n + size - 1) // size))
        idx = ((starts[:, :, None] + np.arange(size)) % n).reshape(count, -1)[:, :n]
        total = np.stack([r[idx].sum(1) for r in losses])
        wins = total == total.min(0)
        freq += (wins / wins.sum(0)).sum(1)
        remaining -= count
    return {k: float(v / draws / len(g)) for g, v in zip(groups, freq) for k in g if v}


def propose(d, card, bank, control, internal):
    """All selection rules share the same check predictions. No refitting or OOF reuse."""
    d = masked(d, d.check)
    if any(len(x) != len(d.check) for x in bank.values()):
        raise ValueError("Provide check predictions only")
    simple = {k: bank[k] for k in internal}

    def pick(pool, purpose):
        return {select(d, dict(card, purpose=purpose), pool, control)["selected"]: 1.0}

    return dict(
        control={control: 1.0},
        guarded=pick(bank, "production"),
        direct=pick(bank, "competition"),
        direct_local=pick(simple, "competition"),
        vote=weights(d, card, bank),
        equal={k: 1.0 / len(bank) for k in bank},
    )


def blend(bank, allocation):
    if (
        not allocation
        or any(k not in bank or not np.isfinite(v) or v < 0 for k, v in allocation.items())
        or abs(sum(allocation.values()) - 1.0) > 1e-8
    ):
        raise ValueError("Forecast weights must be nonnegative and sum to one")
    return sum(bank[k] * v for k, v in sorted(allocation.items()))
