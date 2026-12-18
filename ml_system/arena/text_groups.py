"""Build text split groups before fitting. No network, target access or model required."""

from collections import Counter, defaultdict
from fractions import Fraction
import re
import unicodedata


def _grams(text, width):
    if not isinstance(text, str):
        raise ValueError("Supply text strings")
    normal = unicodedata.normalize("NFKC", text).casefold()
    normal = " ".join(re.findall(r"[^\W_]+", normal))
    if not normal:
        raise ValueError("Empty normalized text")
    if len(normal) < width:
        return {normal}
    return {normal[i : i + width] for i in range(len(normal) - width + 1)}


def components(texts, *, sources=None, threshold=0.85, width=5):
    """Union shared sources and Jaccard matches, including transitive bridges.

    Source keys denote indivisible units such as documents. Group numbers are
    local to this input order. Never use them as model features.
    """
    if isinstance(texts, (str, bytes)) or type(width) is not int or width < 1:
        raise ValueError("Expected text rows and a positive integer width")
    ratio = Fraction(str(threshold))
    if not 0 < ratio <= 1:
        raise ValueError("Threshold must be in (0,1]")
    num, den = ratio.numerator, ratio.denominator
    rows = [_grams(s, width) for s in texts]
    if not rows:
        raise ValueError("No text")
    parents = list(range(len(rows)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def merge(i, j):
        i, j = root(i), root(j)
        parents[max(i, j)] = min(i, j)

    if sources is not None:
        if isinstance(sources, (str, bytes)) or len(sources) != len(rows):
            raise ValueError("Missing or misaligned source keys")
        first = {}
        for i, k in enumerate(sources):
            if not isinstance(k, str) or not k.strip():
                raise ValueError("Invalid source key")
            merge(i, first.setdefault(k, i))
    # A match must share at least ceil(t * |A|) grams with A. Under a
    # common ordering its first shared gram must be in both prefixes.
    frequency = Counter()
    for grams in rows:
        frequency.update(grams)
    postings = defaultdict(list)
    checked = matches = 0
    for i, grams in enumerate(rows):
        n = len(grams)
        lower = (num * n + den - 1) // den
        prefix = sorted(grams, key=lambda g: (frequency[g], g))[: n - lower + 1]
        candidates = set()
        for g in prefix:
            candidates.update(postings[g])
            postings[g].append(i)
        for j in candidates:
            m = len(rows[j])
            if not lower <= m <= n * den // num or root(i) == root(j):
                continue
            checked += 1
            overlap = len(grams & rows[j])
            if overlap * den >= num * (n + m - overlap):
                merge(i, j)
                matches += 1
    groups = [root(i) for i in range(len(rows))]
    sizes = Counter(groups)
    return dict(
        groups=groups,
        components=len(sizes),
        largest=max(sizes.values()),
        verified_pairs=checked,
        similarity_merges=matches,
        width=width,
        threshold=str(ratio),
    )
