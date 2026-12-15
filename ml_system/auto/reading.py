"""After selection, find a portable control, an analogous trial and relevant primary work."""

from .. import methods, papers
from ..semantic import retrieve
from ..semantic_catalog import _key
from ..semantic_terms import words

# Anchor the primary lane to the stated observation. Cross-domain mechanisms
# can still enter the independent analogy lane with an explicit transfer test.
LANES = {
    "table": (
        "table",
        "tabular numeric interactions calibration trees",
        {"Diagnostics", "Selection", "Evaluation"},
    ),
    "text": ("text", "text documents token ngrams vocabulary sparse", {"Diagnostics", "Selection"}),
    "forecast": ("forecast", "time series forecast lag season horizon past", {"Forecast", "Sequences"}),
    "image": ("vision", "image vision pixel spatial augmentation", {"Multimodal", "Architectures"}),
    "ranking": ("retrieval", "ranking relevance retrieval queries group", {"Retrieval"}),
    "waveform": (
        "series",
        "signal waveform temporal convolution filter pooling",
        {"Sequences", "Architectures"},
    ),
    "market": (
        "trading",
        "order book imbalance spread latency fee adverse selection",
        {"Execution", "Quant"},
    ),
}


def leads(card, choice):
    domain = card["domain"]
    c = card["contract"]
    topic, anchors, domains = LANES[domain]
    available = list(card.get("available", []))
    unavailable = list(card.get("unavailable", []))
    exclude = [card["family"], *card.get("exclude", [])]
    blocked = methods.expand(exclude)
    raw = " ".join(
        [card["goal"], card["unit"], card["known_at"], domain, c["metric"], c["split"], choice["selected"]]
    )
    query = raw + " " + anchors
    profile = dict(
        task=domain,
        metric=c["metric"],
        time=c["split"] == "time",
        group=c["split"] == "group",
        available=available,
        unavailable=unavailable,
    )
    ranked = methods.rank(query, exclude=exclude, limit=20, available=available, unavailable=unavailable)
    seen = set()
    out = []

    def add(row):
        key = _key(row["url"])
        if key in seen or key in blocked or _key(row["id"]) in blocked:
            return False
        seen.add(key)
        out.append(row)
        return True

    for h in ranked:
        if h["domain"] not in domains and not (
            h["domain"] == "Calibration" and c.get("task") == "classification"
        ):
            continue
        if h["id"] in {"mle-bench", "freqtrade", "mlfinlab", "factor-mining"} and domain != "market":
            continue
        add(
            dict(
                kind="method",
                **{
                    k: h[k]
                    for k in ("id", "url", "title", "mechanism", "control", "reject", "missing", "evidence")
                }
            )
        )
        if len(out) == 2:
            break

    def priority(p):
        return len(set(words(raw)) & set(words(p["title"] + " " + p["scope"] + " " + p["test"])))

    references = [p for p in papers.load().values() if p["topic"] == topic]
    for p in sorted(references, key=priority, reverse=True):
        if _key(p["sha256"]) in blocked or _key(p["id"]) in blocked:
            continue
        if add(
            dict(
                kind="paper",
                id="paper:" + p["id"],
                url="https://arxiv.org/abs/" + p["id"],
                title=p["title"],
                mechanism=p["reported"],
                control=p["test"],
                reject=p["limit"],
                missing=[],
                evidence=p["scope"],
                pages=sorted({a["page"] for a in p["anchors"]}),
                sha256=p["sha256"],
            )
        ):
            break
    for hit in retrieve(query, profile=profile, exclude=exclude, limit=12):
        if hit["score"] < 0.15:
            continue
        related = set(words(" ".join([hit["title"], hit["method"], hit["mechanism"], hit["scope"]]))) & set(
            words(anchors)
        )
        if not related:
            continue
        # A local failed transfer is useful as a warning but not a positive example.
        if add(
            dict(
                kind="analogy",
                id=hit["id"],
                title=hit["title"],
                url=hit["source"],
                mechanism=hit["mechanism"],
                control=hit["experiment"],
                reject=hit["scope"],
                evidence=hit["decision"] or "Mechanism only. Verify against a matched control.",
                missing=hit["missing"],
                overlap=sorted(related),
                provenance=hit["provenance"],
            )
        ):
            break
    return out
