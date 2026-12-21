"""Second-pass evidence search. No uploads, downloads, agent invocation or quality claims."""

from collections import Counter
from hashlib import sha256
import json
from math import log
from pathlib import Path
import re
from urllib.parse import urlsplit

from ..campaign import solutions

DIGEST = "518bddcc90819dc66c300d6ed9df4c1da6df0251c01e96c654d637962abd8a6b"
# Expand mechanisms and task language, never force a particular contest or model.
CONCEPTS = {
    r"стакан|очеред.*заяв|ликвидн|order.?book|microstructure|hft": "trading volatility liquidity finance financial stocks equities",
    r"магазин|розниц|ритейл|retail|inventory": "sales stores store grocery retail demand forecasting",
    r"кредит|невозврат|за[её]м|borrower|mortgage": "credit default risk loan lending",
    r"очаг|опухол|рентген|lesion|radiograph": "medical imaging disease detection segmentation melanoma pneumothorax",
    r"нападк|оскорб|токсич|abuse|harassment": "toxicity toxic comment classification moderation",
    r"птиц|пернат|avian|bird|bioacoustic": "birds bird birdclef birdsong species audio recognition",
    r"спутник|аэрофот|remote sensing": "earth satellite mapping imagery segmentation",
    r"показ.*товар|рекоменд|корзин|recommend": "recommendation product prediction basket ranking",
    r"спектр|spectroscop": "spectrum spectra regression material chemistry",
    r"голос|аудио|acoustic": "audio sound speech",
    r"мошен|аномал|outlier": "fraud anomaly detection",
    r"задержк|выжива|цензурир|censoring": "survival time event hazard",
}
SCOPES = dict(solutions.SCOPE, lead="Community rank 11–250. Verify placement and access.",
              notebook="Static code relationship. Execution, final use and placement unknown.")
PROFILES = {
    "quick": ["solver"],
    "deep": ["solver", "source reviewer", "challenger"],
    "team": ["solver", "source reviewer", "domain specialist", "independent evaluator"],
}


def index():
    raw = (solutions.ROOT / "transfer.json").read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Changed transfer sources")
    other = json.loads(raw)
    if other["register"] != solutions.REGISTER:
        raise ValueError("Mismatched base")
    return solutions.catalog()[0] + other["rows"]


def find(query, exclude=(), limit=5, expand=True, kind=None):
    if not 1 <= limit <= 30:
        raise ValueError("Choose 1 to 30 results")
    blocked = {solutions.canonical(c) for c in exclude}
    # Preserve the financial phrase without matching unrelated books or purchase orders.
    normalized = re.sub(r"\border[ -]?book(s)?\b", "orderbook", query, flags=re.I) if expand else query
    raw = solutions.terms(normalized)
    added = set()
    if expand:
        for pattern, expansion in CONCEPTS.items():
            if re.search(pattern, query.casefold()):
                added.update(solutions.terms(expansion))
    vocabulary = raw | added
    freq, matches = Counter(), []
    for r in index():
        if r["contest"].lower() in blocked or (kind and kind != r["kind"]):
            continue
        words = r.get("_terms") or solutions.terms(r["contest"] + " " + r.get("title", ""))
        edges = r.get("edges", [])
        methods = solutions.terms(" ".join([*r.get("methods", ()), *(w for e in edges for w in e[1:3])]))
        overlap = vocabulary & (words | methods)
        if overlap:
            matches.append((r, overlap))
            freq.update(overlap)
    order = []
    for r, match in matches:
        affinity = sum((1 if token in raw else .65) * (1 + log((1+len(matches))/(1+freq[token])))
                       for token in sorted(match))
        evidence = {"primary": 1.15, "organizer": 1.15, "directory": .95,
                    "lead": .90, "notebook": 1.0}[r["kind"]]
        if r.get("comparisons"):
            evidence += .08
        rank = r["rank"]
        priority = affinity * evidence * (1 + (.05 / rank if rank else 0))
        order.append((-priority, r["url"], r, match))
    ranked, reserve, seen = [], [], set()
    for neg, _, r, match in sorted(order):
        item = {k: r[k] for k in ("contest", "kind", "url", "rank", "version", "sha256") if k in r}
        item.update(scope=SCOPES[r["kind"]], matched=sorted(match), priority=round(-neg, 4))
        if r.get("comparisons"):
            item["reported"] = r["comparisons"][:1]
        if r.get("edges"):
            item["edges"] = sorted(r["edges"], key=lambda e: -len(match & solutions.terms(" ".join(e[1:3]))))[:4]
        if r["kind"] == "primary":
            item["mentions"] = {k: dict(line=v[0], caution=v[2]) for k, v in r["methods"].items()}
        if r["kind"] == "organizer":
            item["path"] = r["path"]
        (reserve if r["contest"] in seen else ranked).append(item)
        seen.add(r["contest"])
        if len(ranked) >= limit:
            break
    return dict(expanded=sorted(added-raw), leads=(ranked+reserve)[:limit])


def review(records):
    """Record actual reading separately from retrieval. Never accept a URL as a result."""
    if not isinstance(records, list):
        raise ValueError("Supply a list of reading notes")
    sources, evidence, changes = set(), set(), []
    for r in records:
        required = ("url", "kind", "locator", "finding", "limit", "decision")
        if not isinstance(r, dict) or not all(isinstance(r.get(k), str) and r[k].strip() for k in required):
            raise ValueError("Each source needs a URL, kind, locator, finding, limit and decision")
        u = urlsplit(r["url"])
        if u.scheme != "https" or not u.hostname or u.username or u.password:
            raise ValueError("Only public HTTPS citations")
        key = (u.hostname.lower(), u.path.rstrip("/"))
        if key in sources:
            raise ValueError("Combine repeated citations")
        sources.add(key)
        if r["kind"] not in {"paper", "code", "rules", "counterexample", "discussion", "benchmark"}:
            raise ValueError("Unknown evidence type")
        if r["decision"] not in {"change", "retain", "reject", "unknown"}:
            raise ValueError("Unknown decision")
        if r["decision"] == "change":
            if not all(isinstance(r.get(k), str) and r[k].strip() for k in ("before", "after", "test")):
                raise ValueError("Describe the previous decision, revision and comparison")
            if r["before"].strip() == r["after"].strip():
                raise ValueError("No change")
            changes.append(r["url"])
        evidence.add(r["kind"])
    return dict(citations=len(sources), kinds=sorted(evidence), stated_changes=changes,
                check_if_relevant=sorted({"paper", "code", "counterexample", "rules"} - evidence),
                scope="Self-reported notes. Verify the cited material and run the paired test.")


WORK = {
    "solver": ("Task, permitted fit data, metric and limits only",
               "Freeze a runnable independent baseline, failure slices and minimum meaningful scale."),
    "source reviewer": ("Public, permitted sources after independent freeze",
                        "Link claims to passages, contrary evidence, and one decision-changing ablation."),
    "challenger": ("Development errors, study design and cost estimates",
                   "Give a simpler explanation and the cheapest decisive falsifier."),
    "domain specialist": ("Development failures and decision-time constraints",
                          "Derive an alternative mechanism and a case where its prediction differs."),
    "independent evaluator": ("Frozen candidates, resource records and separate evaluator",
                              "Verify isolation, compare the same units, record failures and cost. Keep labels private."),
}


def handoff(profile, mode, minutes=None, reserve=None):
    if (minutes is None) != (reserve is None) or (minutes is not None and
            (type(minutes) is not int or type(reserve) is not int or not 0 < reserve < minutes)):
        raise ValueError("Provide both active minutes and a positive delivery reserve below the total")
    roles = list(PROFILES[profile])
    if mode == "blind":
        roles = ["solver"]
    spec = dict(mode=mode, roles=roles, profile=profile,
                execution="Planning only. One coordinator charges all work. Use separate agents only if authorized and available.",
                assignments={k: dict(input=WORK[k][0], deliver=WORK[k][1]) for k in roles},
                after_wave=["Reproduce failures and inspect group, time, coverage and tail errors.",
                            "Compare an independent proposal, a plausible transfer and a simpler control.",
                            "Use auto allocate with measured costs before the next wave. Protect the first meaningful scale.",
                            "Lock the choice before a fresh audit. Keep the incumbent and report losses."])
    if mode == "offline" and "source reviewer" in roles:
        spec["assignments"]["source reviewer"]["input"] = "Permitted local materials after independent freeze"
    if mode == "blind":
        spec["after_wave"] = ["Keep outside proposals sealed. Use only permitted task materials."]
    if minutes is not None:
        spec["minutes"] = dict(active=minutes, search_ceiling=minutes-reserve, reserve=reserve)
    return spec


def bind(cmds):
    p = cmds.add_parser("scout", help=__doc__)
    p.add_argument("query")
    p.add_argument("--also", action="append", default=[], help="Additional terms or cross-domain mechanism")
    p.add_argument("--mode", choices=["blind", "offline", "open"], default="offline")
    p.add_argument("--profile", choices=PROFILES, default="deep")
    p.add_argument("--exclude", action="append", default=[])
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--kind", choices=sorted(SCOPES))
    p.add_argument(
        "--connections", action="store_true", help="Add a local graph review after independent proposals"
    )
    p.add_argument("--literal", action="store_true")
    p.add_argument("--notes", type=Path)
    p.add_argument("--minutes", type=int)
    p.add_argument("--reserve", type=int)


def main(a):
    spec = handoff(a.profile, a.mode, a.minutes, a.reserve)
    connections = getattr(a, "connections", False)
    if a.mode == "blind":
        if a.notes or a.also or connections:
            raise ValueError("Keep sources outside the blind run")
        spec.update(roles=["solver"], leads=[], next="Freeze an independent prediction and evaluator before looking outside.")
    else:
        query = " ".join([a.query, *a.also])
        spec.update(find(query, a.exclude, a.limit, not a.literal, a.kind))
        if connections:
            from .evidence_routes import find as evidence

            spec["connections"] = evidence(query, exclude=a.exclude, limit=min(a.limit, 3))
        if a.notes:
            spec["review"] = review(json.loads(a.notes.read_bytes()))
        if a.mode == "open":
            spec["search_angles"] = ["Primary data definition, decision clock, rules and metric",
                                     "Original paper and repository with ablations",
                                     "Failure reports, domain counterexamples and alternative mechanisms",
                                     "Closest prior art by equation or operation in an adjacent field"]
            spec["next"] = "Use public terms only. Search externally with the host tools. Record actual findings separately."
        else:
            spec["next"] = "Use permitted local evidence only. Do not fetch links."
    from ..studio.session import publish

    if a.mode != "blind":
        publish(sources=len(spec["leads"]), routes=len(spec.get("connections", {}).get("routes", [])))
    print(json.dumps(spec, ensure_ascii=False, indent=2))
