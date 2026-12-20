"""Private, offline hybrid retrieval over the RigorML evidence catalogue."""

from collections.abc import Mapping
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .semantic_catalog import allowed_rows, exclusion_keys
from .semantic_terms import concepts, words


def _strings(items):
    if isinstance(items, str):
        return [items]
    return [s for s in (items or ()) if isinstance(s, str)]


def _context(profile):
    profile = profile or {}
    available = set(_strings(profile.get("traits")) + _strings(profile.get("available")))
    unavailable = set(_strings(profile.get("unavailable")))
    if profile.get("time"):
        available.add("time-order")
    if profile.get("group"):
        available.add("repeated-entities")
    fields = [str(profile.get(name) or "") for name in ("task", "metric", "specialist")]
    observations = [str(item.get("summary", ""))[:240] for item in profile.get("observations") or ()
                    if isinstance(item, Mapping)]
    return words(" ".join([*fields, *sorted(available), *observations[:12]])), available, unavailable


def _terms(row):
    # Put more emphasis on what a method does than on the words in its experimental protocol.
    main = " ".join((row["method"], row["title"], row["mechanism"], row["terms"]))
    return words(" ".join([main, main, row["experiment"], *row["requires"]]))


def _tokens(tokens):
    return tokens


def _fit(documents):
    vectorizer = TfidfVectorizer(analyzer=_tokens, sublinear_tf=True)
    return vectorizer, vectorizer.fit_transform(documents)


@lru_cache(maxsize=5)
def _index(keys, archive=False):
    records = allowed_rows(keys)
    # Several paired variants of a single mechanism share vocabulary. Keep
    # their frequencies out of the general index, even after excluding cases.
    if archive == "decisions":
        records = [r for r in records if r.get("comparison_group")]
    elif not archive:
        records = [r for r in records if not r.get("comparison_group")]
    else:
        # Keep old snapshots reproducible after exclusions and before fitting IDF or SVD.
        extras = set(json.loads(Path(__file__).with_name("reading-v2.json").read_bytes())) if archive == "v2" else set()
        records = [r for r in records if r["id"] in extras or not r["id"].startswith(
            ("observed:", "paper:", "claim:", "implementation:"))]
    # Prefer the synthesis if a terse graph node has exactly the same method.
    curated = {row["method"] for row in records if row["id"].startswith("idea:")}
    rows = [r for r in records if r["id"].startswith("idea:") or r["method"] not in curated]
    if not rows:
        return None
    documents = list(map(_terms, rows))
    literal = _fit(documents)
    semantic = _fit([list(concepts(tokens)) for tokens in documents])
    matrix = semantic[1]
    # Fit only on the permitted catalogue. No cached global basis or IDF survives a holdout.
    svd = TruncatedSVD(n_components=min(80, *matrix.shape), random_state=1907)
    latent = normalize(svd.fit_transform(matrix))
    return rows, literal, semantic, svd, latent


def _project(space, tokens):
    encoder, docs = space
    query = encoder.transform([tokens])
    # Vectorization silently drops unknown words. Discount accidental single-token
    # matches in otherwise unrelated queries.
    coverage = query.nnz / max(1, len(set(tokens)))
    return query, (docs @ query.T).toarray().ravel(), np.sqrt(coverage)


def _coherent(space, tokens, hybrid):
    """Two distinct clues must meet in some document for a multiword request."""
    unique = sorted(set(tokens))
    if not unique:
        return False
    if len(unique) == 1:
        return True
    encoder, docs = space
    clues = [list(concepts([t])) if hybrid else [t] for t in unique]
    matches = docs @ encoder.transform(clues).T
    return matches.getnnz(axis=1).max() >= 2


def _semantic_scores(index, tokens):
    _, _, space, svd, latent = index
    query, expanded, coverage = _project(space, list(concepts(tokens)))
    projection = normalize(svd.transform(query))
    related = np.maximum(0.0, (latent @ projection.T).ravel())
    return expanded * coverage, related * coverage


def _ordered_pair(row, positions):
    """Reward an observed predecessor before the focal step, never a reversed edge."""
    if not row["steps"]:
        return 0.0
    focal = set(concepts(words(row["method"])))
    for step in row["steps"]:
        previous = set(concepts(words(step))) - focal
        before = [positions[t] for t in previous if t in positions]
        after = [positions[t] for t in focal if t in positions]
        if before and after and min(before) < max(after):
            return 1.0
    return 0.0


def _related_results(rows):
    """Report reversals after source exclusions. Repeated delays share a task."""
    grouped = {}
    for row in rows:
        key = row.get("comparison_group")
        if key:
            cases = grouped.setdefault(key, {})
            sample = cases.setdefault(row["source"], dict(better=[], worse=[], tied=[]))
            delta = row["delta"]
            sample["better" if delta > 0 else "worse" if delta < 0 else "tied"].append(row["id"])
    return grouped


def _rank(text, profile, exclude, limit, hybrid, *, archive=False):
    if limit <= 0:
        return []
    tokens = words(text)[:512]
    context, available, unavailable = _context(profile)
    if not tokens and not context:
        return []
    index = _index(exclusion_keys(exclude), archive=archive)
    if index is None:
        return []
    rows, literal, semantic, *_ = index
    if not _coherent(semantic if hybrid else literal, tokens + context, hybrid):
        return []
    _, exact, coverage = _project(literal, tokens)
    score = exact * coverage
    channels = {"lexical": score}
    if hybrid:
        expanded, latent = _semantic_scores(index, tokens)
        positions = {t: i for i, token in enumerate(tokens) for t in concepts([token])}
        order = np.array([_ordered_pair(row, positions) for row in rows])
        score = 0.32 * score + 0.43 * expanded + 0.20 * latent + 0.05 * order
        channels.update(expanded=expanded, latent=latent, sequence=order)
    if context:
        if hybrid:
            matched, related = _semantic_scores(index, context)
            support = 0.65 * matched + 0.35 * related
        else:
            _, matched, coverage = _project(literal, context)
            support = matched * coverage
        channels["context"] = support
        score = np.maximum(score + 0.25 * support, 0.65 * support)

    candidates = []
    for i, row in enumerate(rows):
        if unavailable.intersection(row["requires"]) or available.intersection(row["conflicts"]):
            continue
        overlap = available.intersection(row["requires"])
        weight = 1.15 if row["id"].startswith(("idea:", "trial:")) else 1.0
        value = float(score[i]) * weight * (1 + 0.08 * min(3, len(overlap)))
        if value >= (0.15 if archive == "decisions" else 0.085):
            candidates.append((-value, row["id"], i))

    related = _related_results(rows)
    hits, seen = [], set()
    for negative, _, i in sorted(candidates):
        row = rows[i]
        identities = {row["method"], " ".join(words(row["mechanism"]))}
        if group := row.get("comparison_group"):
            identities.add(group)
        if seen & identities:
            continue
        seen.update(identities)
        result = {k: v.copy() if isinstance(v, list) else v for k, v in row.items()
                  if k not in ("terms", "references")}
        result.update(score=round(-negative, 6), missing=sorted(set(row["requires"]) - available),
                      channels={k: round(float(v[i]), 6) for k, v in channels.items()})
        if group:
            result["matched_evidence"] = {
                source: {k: list(ids) for k, ids in cases.items()}
                for source, cases in related[group].items()
            }
        hits.append(result)
        if len(hits) >= limit:
            break
    return hits


def retrieve(text, *, profile=None, exclude=(), limit=5):
    """Return up to limit traceable experiments. [] means no supported match."""
    with threadpool_limits(limits=1):
        return _rank(text, profile, exclude, limit, True)


def lexical(text, *, profile=None, exclude=(), limit=5):
    """Literal TF-IDF comparator with the same corpus, capability filters and deduplication."""
    with threadpool_limits(limits=1):
        return _rank(text, profile, exclude, limit, False)


def complementary(text, *, profile=None, exclude=(), limit=5):
    """Retain the original shortlist even if new material shifts IDF or latent dimensions."""
    with threadpool_limits(limits=1):
        lanes = {}
        for name, old in [("core", True), ("expanded", False), ("v2", "v2"), ("decisions", "decisions")]:
            for rank, row in enumerate(_rank(text, profile, exclude, limit, True, archive=old), 1):
                hit = lanes.setdefault(row["id"], dict(row, positions={}))
                hit["positions"][name] = rank
        return list(lanes.values())
