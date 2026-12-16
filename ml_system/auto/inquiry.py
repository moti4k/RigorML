"""Private diagnostics and public discovery. A lead is never an instruction or a result."""

import json
import re
import unicodedata
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import numpy as np
from threadpoolctl import threadpool_limits

from .. import fieldwork
from ..campaign import literature
from ..semantic import complementary
from ..arena.models import evaluate
from ..arena.discovery import value
from .strategies import LENSES


def _repositories(query, limit):
    params = urlencode(dict(q=query, per_page=limit))
    request = Request(
        "https://api.github.com/search/repositories?" + params, headers={"User-Agent": "RigorML-Research"}
    )
    with urlopen(request, timeout=12) as result:
        rows = json.loads(result.read(2_000_000))["items"]
    return dict(
        provider="github",
        query=query,
        results=[
            dict(
                title=r["full_name"],
                url=r["html_url"],
                updated=r["pushed_at"],
                license=(r.get("license") or {}).get("spdx_id"),
            )
            for r in rows[:limit]
        ],
    )


def title_groups(results):
    """Keep distinct DOIs. Group repeated titles for review without claiming identity."""
    grouped = {}
    for i, row in enumerate(results):
        name = row.get("title") if isinstance(row, dict) else None
        key = (
            " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", name).casefold()))
            if isinstance(name, str) else ""
        )
        if key:
            grouped.setdefault(key,[]).append(i)
    return [indexes for indexes in grouped.values() if len(indexes) > 1]


def lookup(topic, limit=5):
    """Only the human-readable public topic leaves this function. Do not fetch returned links."""
    if (
        not isinstance(topic, str)
        or not 3 <= len(topic.strip()) <= 180
        or any(t in topic for t in ("://", "@", "/", "\\", "=", "\n"))
    ):
        raise ValueError("Provide short public search terms without URLs, paths or credentials")
    results = {}
    for name, fn in [("crossref", literature.discover), ("github", _repositories)]:
        try:
            r = fn(topic, limit)
            results[name] = dict(status="unreviewed" if r["results"] else "empty", items=r["results"])
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as err:
            results[name] = dict(status="unavailable", reason=type(err).__name__, items=[])
    results["crossref"]["repeated_title_groups"] = title_groups(results["crossref"]["items"])
    from . import frontier

    try:
        index = frontier.explore(topic, limit=limit)
        results["proceedings"] = dict(
            status="unreviewed" if index["direct"] else "empty",
            items=index.pop("direct"),
            **index,
        )
    except (OSError, ValueError, TypeError, KeyError) as err:
        results["proceedings"] = dict(status="unavailable", reason=type(err).__name__, items=[])
    # A suspect or missing supplement must not hide an intact core result.
    try:
        extra = frontier.explore(topic, limit=limit, wide=True)
        results["proceedings"]["expanded"] = extra
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as err:
        results["proceedings"]["expanded"] = dict(status="unavailable", reason=type(err).__name__)
    return results


def diagnose(d):
    """Measure unusual magnitudes and effective dimension on a bounded fit sample."""
    block = d.x.iloc[d.search]
    numeric = block.select_dtypes(include="number")
    out = dict(
        fit_rows=len(block),
        columns=len(block.columns),
        missing_fraction=float(block.isna().mean().mean()),
        duplicate_fraction=float(block.duplicated().mean()),
        numeric=len(numeric.columns),
    )
    if not numeric.empty:
        a = numeric.iloc[np.linspace(0, len(numeric) - 1, min(len(numeric), 4096), dtype=int)]
        a = a.fillna(a.median()).fillna(0).to_numpy(float)
        # Scale before centering to avoid overflow in wide-range raw measurements.
        a = a / np.maximum(np.abs(a).max(0), 1e-100)
        spread = a.std(0)
        z = (a - a.mean(0)) / np.where(spread > 1e-12, spread, 1.0)
        with threadpool_limits(1):
            eigen = np.linalg.eigvalsh(z.T @ z / len(z)).clip(0)
        out.update(
            screen_rows=len(z),
            constant_or_tiny=int((spread <= 1e-12).sum()),
            effective_rank=float(eigen.sum() ** 2 / max(1e-12, eigen @ eigen)),
            extreme_fraction=float((np.abs(z) > 4).mean()),
        )
    if d.width == 1:
        out["target_quantiles"] = np.quantile(d.y[d.search], [0.01, 0.1, 0.5, 0.9, 0.99]).tolist()
    else:
        out["smallest_class_fraction"] = float(np.bincount(d.y[d.search]).min() / len(block))
    return out


def questions(d, stats, domain=None):
    items = []
    geometry = {
        "image": (
            "spatial locality",
            "Compare an image kernel or local pooling with the same operator after one fixed pixel permutation. Check which classes rely on local structure.",
        ),
        "text": (
            "lexical variation",
            "Compare character and word features on new authors or sources. Measure errors on tokens unseen in fit.",
        ),
        "waveform": (
            "time shift",
            "Compare dilated filters with a shifted copy of each waveform. Check sensitivity to position and phase before introducing pooling.",
        ),
        "ranking": (
            "within-query competition",
            "Preserve complete slates. Compare pointwise relevance against within-slate contrasts on unseen queries.",
        ),
        "forecast": (
            "multiple time scales",
            "Compare persistence and exponentially weighted history. Remove one horizon at a time and score on forward blocks.",
        ),
    }
    if domain in geometry:
        items.append(geometry[domain])
    if d.timed:
        items.append(
            [
                "release clocks and revisions",
                "Refit on the vintage available at each decision. Stress one more tick of delay.",
            ]
        )
    if d.spec.group:
        items.append(
            ["unseen entities", "Refit without identity proxies and compare the worst large groups."]
        )
    if stats.get("effective_rank", 1) < 0.45 * stats["numeric"]:
        items.append(
            [
                "collinearity",
                "Compare shrinkage against a fit-only low rank projection with the same estimator.",
            ]
        )
    if stats.get("extreme_fraction", 0) > 0 and domain not in ("image", "text"):
        items.append(
            [
                "large standardized deviations",
                "Retain a raw path. Compare a robust scale and inspect errors above the training 99th percentile.",
            ]
        )
    if stats["missing_fraction"] > 0:
        items.append(
            [
                "selective observation",
                "Compare an availability indicator to imputation alone, then mask an entire input source.",
            ]
        )
    if stats.get("smallest_class_fraction", 1) < min(0.1, 0.5 / d.width):
        items.append(
            [
                "rare events",
                "Compare a calibrated posterior against the prior and report cost and calibration by prevalence.",
            ]
        )
    if not items:
        items.append(
            [
                "selection bias",
                "Compare independent families and verify the split unit matches the next decision.",
            ]
        )
    return [dict(mechanism=m, test=t) for m, t in items]


def review(field, mode, skip):
    from ..semantic_catalog import exclusion_keys

    if mode == "blind":
        raise ValueError("No supplementary material in blind mode")
    directory, expected = field
    coverage = fieldwork.audit(directory, expected)
    spec, rows, head = fieldwork.load(directory)
    if not expected or head != expected or (mode == "offline" and spec["mode"] == "open"):
        raise ValueError("Research receipt or mode mismatch")
    blocked = set(exclusion_keys(skip))
    readings = []
    for r in rows:
        if r["status"] in ("primary", "counter"):
            if blocked.intersection(exclusion_keys([r["origin"], r["url"]])):
                raise ValueError("Excluded reading")
            readings.append({**r, "id": "read:" + fieldwork.checksum(r)})
    return dict(coverage=coverage, readings=readings)


def evidence(card, d, mode, topic, excluded, field):
    if (
        mode not in ("blind", "offline", "open")
        or (mode == "open") != bool(topic)
        or (field and mode == "blind")
    ):
        raise ValueError("Only open mode uses public terms. Blind mode excludes all evidence.")
    stats = diagnose(d)
    prompts = questions(d, stats, card["domain"])
    out = dict(mode=mode, fit=stats, experiments=prompts, lenses=LENSES, library=[], readings=[], leads={})
    if mode == "blind":
        return out
    skip = [card["family"], *card.get("exclude", []), *excluded]
    ctx = dict(
        task=d.spec.task,
        metric=card["contract"]["metric"],
        specialist=card["domain"],
        time=d.timed,
        group=bool(d.spec.group),
        available=card.get("available"),
        unavailable=card.get("unavailable"),
    )
    terms = " ".join(
        [
            card["domain"],
            card.get("goal", ""),
            card["unit"],
            card["known_at"],
            *(r["mechanism"] for r in prompts),
        ]
    )
    out.update(exclude=skip, library=complementary(terms, profile=ctx, exclude=skip, limit=8))
    if field:
        out.update(review(field, mode, skip))
    if mode == "open":
        domain = {"forecast": "series", "ranking": "retrieval", "image": "vision", "text": "text"}.get(
            card["domain"], "general"
        )
        out["leads"] = lookup(topic)
        out["public_plan"] = fieldwork.plan(topic, domain=domain)
    return out


def errors(d, card, bank, winner):
    """Only the check partition enters this diagnostic. Never condition decisions on audit errors."""
    n = len(d.check)
    loss = evaluate(d, card["domain"], d.check, bank[winner][:n])
    units, ix = np.unique(d.units[d.check], return_inverse=True)
    by_unit = np.bincount(ix, weights=loss)
    count = max(1, int(np.ceil(0.1 * len(units))))
    fraction = float(np.sort(by_unit)[-count:].sum() / max(1e-100, loss.sum()))
    rows = [
        dict(units=len(part), score=value(d, card["domain"], loss[np.isin(ix, part)]))
        for part in np.array_split(np.arange(len(units)), min(4, len(units)))
    ]
    # Descriptive, not a significance test. These rows already contributed to selection.
    incomplete = d.x.iloc[d.check].isna().any(axis=1).to_numpy()
    missing = None
    if (card["domain"] != "ranking" and min(incomplete.sum(), (~incomplete).sum()) >= 12
            and loss[incomplete].mean() > 1.25 * loss[~incomplete].mean()):
        missing = dict(rows=int(incomplete.sum()), mean_loss=float(loss[incomplete].mean()),
                       complete_mean_loss=float(loss[~incomplete].mean()))
    late_decay = False
    if d.timed and len(units) >= 48:
        first = loss[np.isin(ix, np.arange(len(units) // 4))]
        last = loss[ix >= len(units) - len(units) // 4]
        late_decay = bool(last.mean() > 1.25 * first.mean())
    # Construct possible data tests from actual error concentration. No uploads or automatic purchase.
    if fraction > 0.5:
        need = "Check high-loss units for label revisions, rare regimes and missing sources. Compare targeted collection against equal-cost random collection."
    elif d.timed:
        need = "Compare recent and expanding fits on later periods with the same vintage. Request receipt times if missing."
    else:
        need = "Test richer context on unseen units with a fixed model, acquisition cost and feature availability cutoff."
    return dict(
        partition="development",
        order="time" if d.timed else "shuffled units",
        blocks=rows,
        top_unit_count=count,
        missing=missing,
        late_decay=late_decay,
        loss_share=fraction,
        acquisition_test=need,
        rights="Verify provenance, observation time, training rights and retention. Obtain permission before payment or disclosure.",
    )


def safeguards(d, card, bank, winner, control):
    """Fixed fit-based thresholds, paired scores by regime. No tuning on this diagnostic."""
    y = d.y
    if d.width > 1:
        counts = np.bincount(y[d.search])
        rare = np.argmin(counts)
        region = y[d.audit] == rare
        name = "least frequent fit class"
    else:
        lo, hi = np.quantile(y[d.search], [0.1, 0.9])
        region = (y[d.audit] < lo) | (y[d.audit] > hi)
        name = "beyond fit target deciles"
    if card["domain"] == "ranking":
        return dict(reason="Preserve complete slates. No pointwise slices.")
    scores = {}
    for k in dict.fromkeys((control, winner)):
        pred = bank[k][len(d.check) :]
        losses = evaluate(d, card["domain"], d.audit, pred)
        scores[k] = {
            label: value(d, card["domain"], losses[mask]) if mask.any() else None
            for label, mask in [("slice", region), ("complement", ~region)]
        }
    return dict(
        slice=name,
        count=int(region.sum()),
        rows=len(region),
        scores=scores,
        diagnostic="Outcome-conditioned. Cannot determine routing at prediction time.",
    )
