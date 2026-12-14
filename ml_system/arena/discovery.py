"""Build the launch portfolio entirely on search folds, then seal three separate proposal packets."""
from copy import copy
from dataclasses import asdict
from hashlib import sha256
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from ..deep_eda.checks import error_profile
from ..deep_eda.encoding import Encoding
from ..deep_eda.search import Blocks, screen
from ..deep_eda.signals import describe
from ..idea_memory import fingerprint, summarize
from .models import Fold, Recipe, evaluate, validate


def masked(d, keep):
    work = copy(d)
    ids = np.ones(len(d.x), dtype=bool)
    ids[keep] = False
    work.target = None
    work.response = d.response.copy()
    work.y = d.y.copy()
    work.y[ids] = 0
    work.response[ids] = 0
    return work


def signature(p):
    return sha256(np.round(p, 9).astype("<f8").tobytes()).hexdigest()


def value(d, domain, loss):
    mean = float(loss.mean())
    if domain == "ranking" or d.spec.measure == "accuracy":
        return 1-mean
    return mean**.5 if d.spec.measure == "rmse" else mean


def risk(d, loss):
    return float(loss.mean()**(.5 if d.spec.measure == "rmse" else 1.))


def local(domain):
    return Recipe("boost" if domain == "forecast" else "linear", "local")


def propose(d, domain, primary, picks):
    proposals = {}
    base = primary if primary in ("user", "boost", "linear") else "linear"
    for t, stats in picks[:4]:
        proposals[f"error-{t.kind}"] = (base, Recipe(base, t.kind, t.keys, t.delay),
                                      f"Residual cell energy {stats['residual_screen']:.4g}. Add {t.kind}.")
    if len(proposals) < 2:
        proposals["error-scale"] = (base, Recipe(base, "signed"), "Compress heavy amplitudes with signed roots.")
    if domain == "text":
        proposals["study-word"] = ("linear", Recipe("linear", "word"), "Word unigrams and bigrams preserve phrases.")
        proposals["study-char"] = ("linear", Recipe("linear", "char"), "Character n-grams share subword evidence.")
    else:
        proposals["study-forest"] = ("linear", Recipe("forest"), "Average randomized local partitions.")
        if domain != "table":
            other = local(domain).model
            proposals["study-contrast"] = (other, Recipe(other, "contrast"), {
                "forecast": "Add dyadic lags and past differences.",
                "ranking": "Add within-query percentiles.",
                "waveform": "Add phase-invariant Fourier amplitudes.",
                "image": "Add signed horizontal and vertical derivatives.",
            }[domain])
        else:
            proposals["study-kernel"] = ("linear", Recipe("linear", "wave"), "Approximate an RBF with random frequencies.")
    proposals["invent-gain"] = ("linear", Recipe("linear", "gain"),
                                "Divisive inhibition. Separate direction and amplitude with a raw bypass.")
    if domain == "table":
        proposals["invent-root"] = ("linear", Recipe("linear", "signed"),
                                    "Compress amplitude like sensory transduction. Retain the raw response.")
    else:
        proposals["invent-wave"] = ("linear", Recipe("linear", "wave"),
                                    "Sample phase responses and retain the original coordinate system.")
    if len({item[1] for item in proposals.values()}) != len(proposals):
        proposals["error-scale"] = ("boost", Recipe("boost", "signed"), "Test compressed amplitudes with the tree control.")
    return proposals


def start(d, domain, *, period=12, family, control=None, history=(), deadline=None, specialist=False):
    if not family or not isinstance(family, str) or len(family) > 160 or any(c.isspace() for c in family):
        raise ValueError("Supply one stable family ID")
    validate(d, domain, period)
    s = masked(d, d.search)
    launch = dict(linear=Recipe("linear"), boost=Recipe("boost"))
    if control is not None:
        launch = dict(user=Recipe("user"), **launch)
    if domain != "table":
        launch["local"] = local(domain)
    oof, costs = {}, {}
    then = monotonic()
    with threadpool_limits(1):
        folds = [Fold(s, fit, rows, domain, period, control) for fit, rows in s.folds]
        pre = monotonic()-then
        for key, r in launch.items():
            if oof and deadline is not None and monotonic() >= deadline:
                break
            before = monotonic()
            oof[key] = np.concatenate([fold.predict(r) for fold in folds])
            costs[key] = monotonic()-before
        if "boost" in oof:
            oof["mean"] = (oof["linear"]+oof["boost"])*.5
        errors = {key: evaluate(s, domain, s.val, p) for key, p in oof.items()}
        best = min(errors, key=lambda a: errors[a].mean())
        parent = "user" if control is not None else min(
            [k for k in ("boost", "linear") if k in errors], key=lambda k: errors[k].mean())
        before = monotonic()
        enc = Encoding(s, s.search)
        profile, clusters = describe(s, enc)
        blocks = Blocks(s, enc, clusters)
        picks, regions = screen(s, blocks, profile, oof[parent], errors[parent])
        costs["diagnosis"] = monotonic()-before
    proposals = propose(s, domain, parent, picks)
    if specialist:
        from .specialist import applicable
        if not applicable(d, domain):
            raise ValueError("Specialist exceeds the registered task or size envelope")
        proposals["transfer-specialist"] = ("linear" if domain == "table" else "local", Recipe("specialist"), {
            "table": "Test a small Gaussian process with learned length scales against linear shrinkage.",
            "waveform": "Combine shape, frequency and dilated filters in a kernel classifier.",
            "forecast": "Choose ridge shrinkage on past origins for causal lag and periodic features.",
        }[domain])
    profile_loss = error_profile(s, s.val, oof[parent], errors[parent])
    g = profile["geometry"]
    traits = dict(concentration=round(min(1., profile_loss["top_decile_loss_share"] or 0.), 4),
                  width=min(1., len(d.x.columns)/128), effective_rank=min(1., g["effective_rank"]/len(g["columns"])) if g else 0.,
                  log_rows=min(1., float(np.log10(len(d.search))/6)),
                  repeated=profile["duplicates"]["repeated_rows"]/len(d.search))
    metric = "ndcg10" if domain == "ranking" else d.spec.measure
    report = dict(domain=domain, metric=metric, split=s.spec.split, search_rows=len(s.search), outputs=s.width,
                  traits=traits, parent=parent, scores={k: value(s, domain, v) for k, v in errors.items()},
                  folds={k: [value(s, domain, v[s.fold_id == j]) for j in range(len(s.folds))] for k, v in errors.items()},
                  menu={k: why for k, (_, _, why) in proposals.items()})
    contexts = {k: dict(domain=domain, metric=metric, direction="max" if metric in ("accuracy", "ndcg10") else "min",
                        traits=traits, baseline="arena16-"+k) for k in launch}
    memory = {k: summarize(q, history, [family]) for k, q in contexts.items()} if history else {}
    return dict(packet=report, family=family, period=period, profile=profile, quarantine=enc.quarantine,
                parent=parent, preferred=best, menu=proposals, starters={k: r for k, r in launch.items() if k in oof},
                regions=regions, costs=costs, preprocess_seconds=pre, contexts=contexts, memory=memory,
                proposals_sha256=fingerprint({k: asdict(r) for k, (_, r, _) in proposals.items()}),
                oof=oof, discovery={k: signature(p) for k, p in oof.items()})
