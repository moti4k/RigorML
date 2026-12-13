"""Route the knowledge-assisted branch and compare policies across source families.

No archive is loaded by this module. Only the caller's approved paired history is
eligible for routing. Keep its recommendations out of the independent first pass.
"""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
import math
from statistics import fmean
import unicodedata


@dataclass(frozen=True)
class Specialist:
    requires_any: tuple[str, ...]
    queries: tuple[str, ...]
    checks: tuple[str, ...]
    models: tuple[str, ...]


# Order also defines the deterministic rule when more than one input type is present.
REGISTRY = {
    "retrieval": Specialist(
        ("retrieval", "query-groups"),
        ("query document retrieval candidate recall", "ranking relevance hard negatives"),
        ("Measure recall before reranking.", "Keep queries and their judgments together."),
        ("bm25", "tfidf", "reranker")),
    "vision": Specialist(
        ("image-input",),
        ("image classification transfer learning", "near duplicate image validation"),
        ("Check duplicate images across partitions.", "Ablate augmentations on complete validation units."),
        ("linear probe", "convolutional network")),
    "text": Specialist(
        ("text-input",),
        ("sparse text word and character features", "document length and template duplication"),
        ("Fit the vocabulary inside each fold.", "Compare lexical features with a length-only control."),
        ("tfidf", "linear")),
    "temporal": Specialist(
        ("time-order",),
        ("chronological validation lagged features", "regime change rolling windows"),
        ("Check release times and label delays.", "Compare expanding and rolling windows."),
        ("lagged linear", "boosted trees")),
    "grouped": Specialist(
        ("repeated-entities",),
        ("unseen entity generalization", "grouped validation repeated measures"),
        ("Separate repeated entities.", "Compare with an identity-free model."),
        ("regularized linear", "boosted trees")),
    "tabular": Specialist(
        ("tabular-input", "numeric-input", "categorical-input"),
        ("mixed tabular regression classification", "fold local categorical and missing value handling"),
        ("Check missingness and rare levels.", "Ablate nonlinear terms against a regularized baseline."),
        ("regularized linear", "boosted trees")),
    "general": Specialist(
        (), ("validation design simple baseline",),
        ("Keep the split, budget and metric fixed across candidates.",),
        ("baseline",)),
}

# These are the only dimensions used for similarity. No names, scores, parameters,
# arbitrary user text, or values from other tasks enter the predictor.
TRAITS = frozenset(t for spec in REGISTRY.values() for t in spec.requires_any) | {
    "supervised-classification", "supervised-regression", "high-cardinality-input",
    "missing-fields", "shift", "sign-reversal", "nonlinear", "interaction", "redundancy",
    "repeated-inputs", "multiple-targets", "auc-ranking-metric", "ranking",
}
MIN_FAMILIES = 3
MIN_SIMILARITY = .5
MIN_GAIN = .01


def _traits(profile):
    raw = profile.get("traits", ())
    if not isinstance(raw, (tuple, list, set, frozenset)) or not all(isinstance(t, str) for t in raw):
        raise ValueError("Provide a collection of task traits")
    return TRAITS.intersection(raw)


def _eligible(traits):
    return [k for k, spec in REGISTRY.items() if not traits.isdisjoint(spec.requires_any)]


def _identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Provide non-empty family and task identifiers")
    return unicodedata.normalize("NFKC", value).strip().casefold()


def _gain(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not -1 <= value <= 1:
        raise ValueError("Gain must be finite and normalized to [-1, 1]")
    return float(value)


def _context(row):
    """Match resource and release labels exactly, including their absence."""
    budget, version = row.get("budget"), row.get("version")
    if budget is not None:
        if isinstance(budget, str):
            if not budget.strip():
                raise ValueError("Empty budget label")
        elif type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0:
            raise ValueError("Use a positive budget or a fixed resource contract label")
    if version is not None and (not isinstance(version, str) or not version.strip()):
        raise ValueError("Use a non-empty version label")
    return budget, version


def _panels(records):
    panels, owners = {}, {}
    for row in records:
        if not isinstance(row, Mapping) or "traits" not in row:
            raise ValueError("Expected paired records with task traits")
        if row.get("scope", "development") not in ("development", "development_only"):
            raise ValueError("Only paired development records may train the router")
        family = _identifier(row.get("family"))
        task = _identifier(row.get("task_id", family))
        if owners.setdefault(task, family) != family:
            raise ValueError("The same task cannot belong to multiple source families")
        seed = row.get("seed", 42)
        if type(seed) is not int or seed < 0:
            raise ValueError("Use a nonnegative integer seed")
        traits = _traits(row)
        name = row.get("specialist")
        if not isinstance(name, str) or (name != "general" and name not in _eligible(traits)):
            raise ValueError("Compare an eligible specialist with the implicit general baseline")
        key = (family, task, seed)
        context = _context(row)
        panel = panels.setdefault(key, dict(family=family, task_id=task, seed=seed, traits=traits,
                                            context=context, outcomes={}, probe_gains={}))
        if panel["traits"] != traits or panel["context"] != context or name in panel["outcomes"]:
            raise ValueError("Conflicting traits, resource contract or duplicate specialist in panel")
        valid = row.get("valid", True)
        if type(valid) is not bool:
            raise ValueError("Specify a boolean validity flag")
        gain = _gain(row.get("gain")) if valid else -1.
        if name == "general" and (gain != 0. or row.get("probe_gain") is not None):
            raise ValueError("An explicit general baseline must be valid and have zero gain")
        panel["outcomes"][name] = (gain, valid)
        if row.get("probe_gain") is not None:
            panel["probe_gains"][name] = _gain(row["probe_gain"])
    return [panels[k] for k in sorted(panels)]


def _family_means(rows):
    # Different seeds or many variants of a single source do not create more votes.
    tasks = defaultdict(list)
    for family, task, gain in rows:
        tasks[family, task].append(gain)
    families = defaultdict(list)
    for (family, _), gains in tasks.items():
        families[family].append(fmean(gains))
    return {f: fmean(gains) for f, gains in sorted(families.items())}


def _learn(traits, family, context, panels, names):
    """Estimate per-specialist gains from other, structurally similar families."""
    evidence = defaultdict(list)
    for panel in panels:
        if panel["family"] == family or panel["context"] != context:
            continue
        past = panel["traits"]
        if len(past & traits) < MIN_SIMILARITY * len(past | traits):
            continue
        for name in names:
            if name in panel["outcomes"]:
                gain, _ = panel["outcomes"][name]
                evidence[name].append((panel["family"], panel["task_id"], gain))
    support, scores = 0, {}
    for name in names:
        by_family = _family_means(evidence[name])
        n = len(by_family)
        support = max(support, n)
        if n < MIN_FAMILIES:
            continue
        gains = by_family.values()
        if sum(g > 0 for g in gains) >= .75 * n and fmean(gains) >= MIN_GAIN:
            scores[name] = (fmean(gains), n)
    if not scores:
        return "general", "Insufficient consistent gains on other source families.", support
    ranked = sorted(scores, key=lambda k: -scores[k][0])
    name = ranked[0]
    gain, n = scores[name]
    if len(ranked) > 1 and gain - scores[ranked[1]][0] < MIN_GAIN:
        return "general", "No clear advantage between supported specialists.", n
    return name, f"Positive paired evidence on similar tasks from {n} other families.", n


def _select(traits, mode, family=None, context=None, panels=(), probes=None):
    names = _eligible(traits)
    if mode == "general":
        return "general", "Fixed general baseline.", 0
    if mode not in ("static", "learned", "auto", "probe"):
        raise ValueError("Unknown specialist policy")
    if not names:
        return "general", "No recognized input or validation structure.", 0
    if mode == "static":
        return names[0], "Deterministic priority rule on the observed task traits.", 0
    if mode == "probe":
        if not isinstance(probes, Mapping) or set(probes) != set(names):
            return "general", "Incomplete development probe panel.", 0
        scores = {name: _gain(probes[name]) for name in names}
        ranked = sorted(scores, key=lambda k: -scores[k])
        runner_up = max(0., scores[ranked[1]]) if len(ranked) > 1 else 0.
        if scores[ranked[0]] - runner_up >= MIN_GAIN:
            return ranked[0], "Clear advantage in separate development probes.", 0
        return "general", "Development probes were weak or inconclusive.", 0
    if not family:
        return "general", "Missing source family for exclusion.", 0
    return _learn(traits, family, context, panels, names)


def route(profile, *, history=(), mode="auto"):
    """Suggest a route for branch B or after independent ideas are locked.

    Use profile['traits'] from development and a canonical profile['family'].
    auto uses the learned policy with conservative fallback. See evaluate_routes
    for the paired history schema. Only probe mode consumes profile['probe_gains'],
    a mapping of eligible specialists to independent development probe gains.
    """
    traits = _traits(profile)
    family, context, panels = None, None, ()
    if mode in ("learned", "auto") and profile.get("family"):
        family = _identifier(profile["family"])
        context = _context(profile)
        panels = _panels(history)
    name, reason, support = _select(traits, mode, family, context, panels, profile.get("probe_gains", {}))
    spec = REGISTRY[name]
    return dict(specialist=name, mode=mode, reason=reason, support=support,
                fallback=name == "general" and mode != "general",
                static_candidate=next(iter(_eligible(traits)), "general"),
                queries=list(spec.queries), checks=list(spec.checks), models=list(spec.models))


def _outcome(panel, name):
    if name == "general":
        return 0., True
    return panel["outcomes"].get(name, (None, None))


def _report(assignments):
    """Retain failed runs and mark incomplete comparisons as unscorable."""
    measured, gains = [], []
    missing, failures, fallbacks = 0, 0, 0
    incomplete = set()
    for panel, name, fallback in assignments:
        gain, valid = _outcome(panel, name)
        fallbacks += int(fallback)
        if gain is None:
            missing += 1
            incomplete.add(panel["family"])
            continue
        failures += int(not valid)
        gains.append(gain)
        measured.append((panel["family"], panel["task_id"], gain))
    family_gains = _family_means(measured)
    family_gains.update(dict.fromkeys(sorted(incomplete)))
    losses = sum(g < 0 for g in gains)
    return dict(panels=len(assignments), wins=sum(g > 0 for g in gains), ties=gains.count(0.),
                losses=losses, fallbacks=fallbacks, wrong_assignments=losses, failures=failures,
                missing=missing, coverage=len(measured) / len(assignments),
                mean_gain=None if missing else fmean(family_gains.values()), family_gains=family_gains)


def evaluate_routes(records):
    """Replay paired measurements with each entire source family held out.

    One record per task/seed/specialist compared with general on the same split:
    {"family": "source-a", "task_id": "source-a-v1", "seed": 42,
     "traits": ["tabular-input"], "specialist": "tabular", "gain": 0.06,
     "valid": true, "budget": "cpu-60s", "version": "v1", "probe_gain": 0.03}.

    family, traits, specialist and gain are required. task_id defaults to family,
    seed to 42 and valid to true. A failed trial (valid=false) gets -1 even if
    gain is absent. Normalize paired gains to [-1, 1] with positive meaning better.
    Optional probe_gain must come from separate development trials. Use the same
    total budget including analysis and any probes, and the same release throughout.
    A scope label, if supplied, must be development or development_only. Include
    a general record with gain=0 for tasks without a measured specialist.
    Never pass confirmation or test scores into live routing.

    Policies include general, static, learned, and probe when available. Counts
    are per panel. Means average seeds, tasks and then families with equal weight.
    A missing chosen counterfactual makes mean_gain null and lowers coverage.
    """
    panels = _panels(records)
    if not panels or len({p["context"] for p in panels}) != 1:
        raise ValueError("Provide paired trials under one common budget and version")
    modes = ["general", "static", "learned"]
    if any(p["probe_gains"] for p in panels):
        modes.append("probe")
    assignments, direct = defaultdict(list), defaultdict(list)
    decisions = []
    for panel in panels:
        traits = panel["traits"]
        for name in _eligible(traits):
            direct[name].append((panel, name, False))
        choices = {}
        for mode in modes:
            name, reason, support = _select(traits, mode, panel["family"], panel["context"], panels,
                                            panel["probe_gains"])
            fallback = name == "general" and mode != "general"
            assignments[mode].append((panel, name, fallback))
            gain, valid = _outcome(panel, name)
            choices[mode] = dict(specialist=name, reason=reason, support=support,
                                 fallback=fallback, gain=gain, valid=valid)
        decisions.append(dict(family=panel["family"], task_id=panel["task_id"],
                              seed=panel["seed"], policies=choices))
    return dict(families=len({p["family"] for p in panels}), tasks=len({p["task_id"] for p in panels}),
                panels=len(panels), policies={k: _report(v) for k, v in assignments.items()},
                specialists={k: _report(v) for k, v in direct.items()}, decisions=decisions)
