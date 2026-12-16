"""Generate and screen alternatives on search folds, before a single ensemble challenge."""

from time import monotonic
import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import euclidean_distances
from .discovery import signature
from .models import Recipe, evaluate

MECHANISMS = {
    "neighbours": "Curved local similarity to examples in this fold",
    "products": "Non-additive interactions between standardized projections",
    "thresholds": "Separate both tails of deviations from a typical projection",
    "angles": "Direction after removing magnitude, with the original measurements retained",
}


def features(x, fit, op, seed):
    """Fit anchors, scales and projection thresholds only on the current training subset."""
    _, family, size = op.split(":")
    k = int(size)
    if family not in MECHANISMS or k <= 0 or max(x.shape) * k > 16_000_000:
        raise ValueError("Invalid or oversized feature block")
    rng = np.random.default_rng(seed)
    if family == "neighbours":
        centers = x[rng.choice(fit, size=min(k, len(fit)), replace=False)]
        dist = euclidean_distances(x, centers, squared=True)
        scale = np.median(dist[fit], axis=0)
        z = np.exp(-dist / np.maximum(scale, 1e-8))
    else:
        axes = rng.normal(size=(k, x.shape[1])) / np.sqrt(max(x.shape[1], 1))
        z = x @ axes.T
        z -= np.median(z[fit], axis=0)
        z /= np.maximum(z[fit].std(axis=0), 1e-6)
        z = np.clip(z, -8, 8)
        if family == "products":
            z *= np.roll(z, 1, axis=1)
        elif family == "thresholds":
            z = np.abs(z)
        else:
            z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
            z *= np.sqrt(k)
    return sparse.hstack((x, z), format="csr")


def menu(d, domain, occupied):
    """Keep distinct families. Let data size determine useful widths."""
    width = max(8, min(32, len(d.search) // 8))
    result = {}
    if domain != "table":
        ops = ["word", "char"] if domain == "text" else ["contrast", "local"]
        result["structure"] = [
            Recipe(m, op)
            for m in ("linear", "forest")
            for op in ops
            if Recipe(m, op) not in occupied
        ]
    for name in MECHANISMS:
        result[name] = []
        size = width
        while size <= max(8, len(d.search)) and max(d.x.shape) * size <= 16_000_000:
            op = f"geometry:{name}:{size}"
            result[name].extend([Recipe("linear", op), Recipe("forest", op)])
            size *= 2
    return {k: v for k, v in result.items() if v}


def next_family(groups, records):
    available = [k for k, v in groups.items() if v]
    if not available:
        return None
    seen = {k: [r for r in records if r["family"] == k] for k in available}
    # Each mechanism gets its first test. Never repeat a losing or duplicate
    # direction while an alternative is still available.
    for family, rows in seen.items():
        if not rows:
            return family
    if len(available) > 1 and records[-1]["family"] in available:
        last = records[-1]
        if (
            last["gain"] <= 0
            or len(records) > 1
            and records[-2]["family"] == last["family"]
        ):
            available.remove(last["family"])

    def priority(k):
        rows = seen[k]
        return sum(r["gain"] for r in rows) / (len(rows) + 1) + 0.02 / np.sqrt(
            len(rows)
        )

    return max(available, key=priority)


def explore(d, domain, candidates, slots, until, fitter, occupied):
    """Rank by marginal performance against an immutable starter on identical inner rows."""
    groups = menu(d, domain, occupied)
    records = []

    def error(p):
        return float(evaluate(d, domain, d.val, p).mean())

    anchor = min(candidates.values(), key=error)
    base = error(anchor)
    known = {signature(p) for p in candidates.values()}
    reason = "proposal limit"
    while len(records) < slots:
        family = next_family(groups, records)
        if family is None:
            reason = "current mechanisms exhausted"
            break
        recipe = groups[family].pop(0)
        prior = [v["seconds"] for v in records if v["model"] == recipe.model]
        started = monotonic()
        if started + (np.median(prior) if prior else 0) >= until:
            reason = "preserve confirmation and export"
            break
        row = dict(
            family=family,
            model=recipe.model,
            recipe=recipe.key,
            gain=0.0,
            mechanism=MECHANISMS.get(family, "Domain-specific representation"),
        )
        try:
            p = fitter(recipe)
            single = error(p)
            blend = error((p + anchor) / 2)
            tag = signature(p)
            row.update(oof=tag, loss=single, pair_loss=blend)
            if tag in known:
                row["status"] = "duplicate"
            else:
                row["status"] = "measured"
                known.add(tag)
                candidates[recipe] = p
                row["gain"] = (base - min(single, blend)) / max(abs(base), 1e-12)
        except (ValueError, FloatingPointError, ArithmeticError) as exc:
            row.update(status="failed", error=type(exc).__name__)
        row["seconds"] = monotonic() - started
        records.append(row)
    return dict(
        anchor_loss=base,
        proposed=slots,
        records=records,
        stop=reason,
        unused=slots - len(records),
        remaining=sum(len(v) for v in groups.values()),
    )
