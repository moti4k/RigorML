"""Separate a conditional association from an actual improvement over a prediction rule."""

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from ..deep_eda.checks import holm
from ..deep_eda.design import Contract, Design
from ..deep_eda.encoding import Encoding, codes, losses, oof, predict, relative_gain, score
from ..deep_eda.signals import mutual
from .seal import save, sha


def joint(x, z):
    # Compact occupied cells. The theoretical product can be much larger than the sample.
    return np.unique(x.astype(np.int64) * (int(z.max()) + 1) + z, return_inverse=True)[1]


def conditional(x, y, z):
    return max(0.0, mutual(joint(x, z), y) - mutual(z, y))


def permute(x, y, z, draws, rng):
    """I(X;Y|Z). Keep each discrete stratum's margins fixed, including singleton strata."""
    cells = joint(x, z)
    groups = [np.flatnonzero(z == value) for value in np.unique(z)]
    movable = [ix for ix in groups if np.ptp(y[ix]) and np.ptp(x[ix])]
    if not movable:
        return None
    # I(Z;Y) is constant over these permutations.
    actual = mutual(cells, y)
    samples = y.copy()
    exceed = 0
    for _ in range(draws):
        for ix in movable:
            samples[ix] = rng.permutation(y[ix])
        exceed += mutual(cells, samples) >= actual - 1e-12
    return (exceed + 1) / (draws + 1)


def reference(d, encoder, forecast=None):
    if forecast is not None:
        columns = ["prediction"] if d.width == 1 else [f"p{i}" for i in range(d.width)]
        rows = np.r_[d.val, d.check]
        tokens = d.layout().iloc[rows].token
        if (
            list(forecast) != ["token", *columns]
            or not forecast.token.is_unique
            or set(forecast.token) != set(tokens)
        ):
            raise ValueError("Provide unique search OOF and check tokens only")
        values = forecast.set_index("token").loc[tokens, columns].to_numpy(float)
        if not np.isfinite(values).all() or np.abs(values).max() > 1e100:
            raise ValueError("Invalid prediction")
        if d.width > 1 and (
            values.min() < 0 or values.max() > 1 or not np.allclose(values.sum(1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("Expected probability rows in sorted class order")
        return values[: len(d.val)], values[len(d.val) :]
    return oof(d)[0], predict(d, encoder, d.search, d.check)


def shortlist(d, encoder, baseline):
    """Freeze a single predictor and a distinct joint cell on search alone."""
    residuals = d.response[d.val] - baseline
    norm = np.linalg.norm(residuals) or 1.0
    rng = np.random.default_rng(d.spec.seed + 211)
    ix = np.sort(rng.choice(len(d.val), min(4096, len(d.val)), replace=False))
    rows = d.val[ix]
    res = residuals[ix] / norm

    def strength(code):
        sums = np.zeros((int(code.max()) + 1, d.width))
        np.add.at(sums, code, res)
        return float((sums**2 / (20 + np.bincount(code)[:, None])).sum())

    blocks = {name: field.code for name, field in encoder.fields.items() if np.ptp(field.code[d.search])}
    if not blocks:
        return []
    screen = {k: strength(v[rows]) for k, v in blocks.items()}
    keys = sorted(blocks, key=lambda k: (-screen[k], k))
    single = keys[0]
    picks = [([single], blocks[single], screen[single])]
    # Give interactions with weak marginals a route into the shortlist.
    subset = keys[:8] + list(rng.permutation(keys[8:])[:8])
    if len(keys) >= 2:

        def extra(pair):
            a, b = pair
            return strength(16 * blocks[a][rows] + blocks[b][rows]) - max(screen[a], screen[b])

        pair = max(combinations(subset, 2), key=extra)
        picks.append((list(pair), 16 * blocks[pair[0]] + blocks[pair[1]], extra(pair)))
    return picks


def adjust(d, code, oof_pred, base, query):
    """One regularized cell effect learned from out-of-fold residuals. Unknown cells add zero."""
    sums = np.zeros((256, d.width))
    np.add.at(sums, code[d.val], d.response[d.val] - oof_pred)
    n = np.bincount(code[d.val], minlength=len(sums))
    shift = (sums / (n[:, None] + 20))[code[query]]
    if d.width == 1:
        return base + shift
    # Bound an additive correction away from 0 without changing an untouched row.
    changed = np.any(shift != 0, axis=1)
    out = base.copy()
    q = np.clip(out[changed] + shift[changed], 1e-4, 1.0)
    out[changed] = q / q.sum(1, keepdims=True)
    return out


def probe(d, forecast=None):
    enc = Encoding(d, d.search)
    train, base = reference(d, enc, forecast)
    specs = shortlist(d, enc, train)
    query = d.check
    # Estimate cuts from search, never from checking outcomes.
    if d.width == 1:
        together = np.r_[train[:, 0], base[:, 0]]
        z = codes(together, np.arange(len(train)), 4)[len(train) :]
        y = np.searchsorted(np.unique(np.quantile(d.y[d.search], [0.25, 0.5, 0.75])), d.y[query])
    else:
        z = 2 * base.argmax(1) + (base.max(1) > np.median(train.max(1)))
        y = d.y[query]
    baseline_loss = losses(d, query, base)
    iid = d.spec.split == "iid" and len(np.unique(d.units[query])) == len(query)
    rng = np.random.default_rng(d.spec.seed + 1945)
    sample = np.sort(rng.choice(len(query), min(len(query), 2048), replace=False))
    entries, raw = [], []
    for names, code, strength in specs:
        pred = adjust(d, code, train, base, query)
        candidate = losses(d, query, pred)
        delta = baseline_loss - candidate
        x, target, strata = code[query][sample], y[sample], z[sample]
        n_wins, n_losses = int((delta > 0).sum()), int((delta < 0).sum())
        p_info = p_win = None
        if iid:
            p_info = permute(x, target, strata, d.spec.permutations, rng)
            if n_wins + n_losses:
                p_win = float(binomtest(n_wins, n_wins + n_losses, 0.5, alternative="greater").pvalue)
        raw.extend([p_info, p_win])
        entries.append(
            dict(
                columns=names,
                screen=strength,
                conditional_nats=conditional(x, target, strata),
                marginal_nats=mutual(x, target),
                cells=len(np.unique(joint(x, strata))),
                p_info=p_info,
                p_win=p_win,
                score=score(d, candidate),
                relative_gain=relative_gain(d, baseline_loss, candidate),
                wins=n_wins,
                losses=n_losses,
                ties=len(query) - n_wins - n_losses,
            )
        )
    adj = holm(raw)
    for i, entry in enumerate(entries):
        info, win = adj[2 * i : 2 * i + 2]
        gain = entry["relative_gain"]
        signal = info is not None and info <= 0.05
        improves = gain is not None and gain > d.spec.margin
        if signal and improves and win is not None and win <= 0.05:
            decision = "replicate"
        elif signal:
            decision = "association_only"
        elif improves:
            decision = "unconfirmed_gain"
        else:
            decision = "retain_control"
        entry.update(holm_info=info, holm_win=win, decision=decision)
    return (
        dict(
            schema=1,
            split=d.spec.split,
            metric=d.spec.measure,
            margin=d.spec.margin,
            reference="external" if forecast is not None else "linear",
            control=score(d, baseline_loss),
            search_errors=len(d.val),
            check_rows=len(query),
            test_rows=len(sample),
            permutations=d.spec.permutations if iid else 0,
            resolution=1 / (d.spec.permutations + 1) if iid else None,
            scope="Development only. Test conditional independence within forecast bins and the probability of lower paired loss among non-ties. Holm across both families. Neither test establishes an improvement in mean risk.",
            inference="Assumes independent exchangeable examples"
            if iid
            else "Descriptive only for groups, time or repeated checking rows",
            conditioning="Forecast quartile" if d.width == 1 else "Predicted class and high/low confidence",
            outcomes="Search target quartiles" if d.width == 1 else "Class",
            candidates=entries,
        ),
        specs,
        train,
    )


def bind(cmds):
    p = cmds.add_parser(
        "math", help="Probe conditional information and repair a prediction on development rows"
    )
    p.add_argument("data", type=Path)
    p.add_argument("card", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--layout",
        action="store_true",
        help="Export positions, split membership and tokens for native forecasts",
    )
    group.add_argument("--forecasts", type=Path)
    p.add_argument("out", type=Path)


def main(a):
    from threadpoolctl import threadpool_limits

    card = json.loads(a.card.read_bytes())
    spec = Contract(**card.get("contract", card))
    d = Design(pd.read_csv(a.data), spec)
    if a.layout:
        table = d.layout()
        table.loc[~table.phase.isin(["search", "check"]), "token"] = ""
        table.to_csv(a.out, index=False, mode="x")
        print(json.dumps(dict(receipt=sha(a.out))))
        return
    forecast = pd.read_csv(a.forecasts) if a.forecasts else None
    with threadpool_limits(limits=1):
        report, _, _ = probe(d, forecast)
    report.update(
        input_sha256=sha(a.data),
        card_sha256=sha(a.card),
        forecasts_sha256=sha(a.forecasts) if a.forecasts else None,
    )
    print(json.dumps(dict(receipt=save(a.out, report), **report), allow_nan=False))
