"""Build a reading queue from a research ledger without promoting search hits to evidence."""

from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata
import time
from urllib.parse import unquote, urlsplit

from . import fieldwork, literature, notices


def register(actions):
    p = actions.add_parser(
        "explore", help="Compare local leads, contradictions, citations and analogies"
    )
    p.add_argument("folder", type=Path)
    p.add_argument("brief", type=Path)
    p.add_argument("--catalog", type=Path, help="Permitted JSONL, one source per line")
    p.add_argument(
        "--public",
        action="append",
        default=[],
        help="Send only these explicit public words to Crossref",
    )
    p.add_argument(
        "--encoder", type=Path, help="Optional trusted local BGE-M3 snapshot"
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--route",
        choices=("words", "structure", "feedback", "dense", "hybrid", "combined"),
    )
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--expect")
    p.add_argument(
        "--expect-sources", help="Verify a gathered catalog digest before ranking"
    )
    p.add_argument(
        "--save-catalog",
        type=Path,
        help="Save an exclusive local JSONL snapshot for replay",
    )


def key(s):
    if not isinstance(s, str) or not s.strip():
        raise ValueError("Expected nonempty text")
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def address(url, *, ledger=False):
    key(url)
    u = urlsplit(url)
    if (
        u.scheme != "https"
        or not u.hostname
        or u.username is not None
        or u.password is not None
        or (u.query and not ledger)
        or any(c.isspace() for c in url)
    ):
        raise ValueError(
            "Supply canonical HTTPS links without credentials or query strings"
        )
    path = unquote(u.path).rstrip("/")
    if u.hostname in ("dx.doi.org", "doi.org"):
        return "doi.org" + path.casefold()
    if u.hostname in ("arxiv.org", "www.arxiv.org") and path.startswith(
        ("/abs/", "/pdf/")
    ):
        return "arxiv.org/" + re.sub(r"(v\d+)?(\.pdf)?$", "", path.split("/", 2)[2])
    return u.netloc.lower() + path + ("?" + u.query if u.query else "")


def strings(row, name):
    seq = row.get(name, [])
    if not isinstance(seq, list):
        raise ValueError(f"{name} must be a list")
    return {key(s) for s in seq}


def questions(topic, brief):
    if (
        not isinstance(brief, dict)
        or not isinstance(brief.get("transfers"), list)
        or not brief["transfers"]
    ):
        raise ValueError("Describe at least one adjacent mechanism and where it fails")
    lanes = {"direct": topic, "rival": brief["rival"], "mechanism": brief["mechanism"]}
    for bridge in brief["transfers"]:
        if not isinstance(bridge, dict):
            raise ValueError("Use a transfer object")
        for field in ("field", "relation", "breaks", "test"):
            key(bridge[field])
        name = "transfer/" + key(bridge["field"])
        if name in lanes:
            raise ValueError("Give each transfer a distinct field")
        lanes[name] = bridge["field"] + " " + bridge["relation"]
    if len(set(map(key, lanes.values()))) != len(lanes):
        raise ValueError("Use distinct questions")
    return lanes


def validate_public(public):
    if len(public) > 8 or any(
        not 3 <= len(s.strip()) <= 180
        or re.search(
            r"(?i)(?:kgat_|ghp_|github_pat_|sk-|bearer |api[_ ]?key|[a-f0-9]{32})", s
        )
        or not re.fullmatch(r"[\w ,().+-]+", s)
        for s in public
    ):
        raise ValueError(
            "Use up to eight short public terms without paths or credentials"
        )


def collect(mode, public, catalog):
    if mode == "blind" or (public and mode != "open"):
        raise ValueError("Research boundary forbids this lookup")
    validate_public(public)
    rows = []
    if catalog:
        with catalog.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    log = []
    if public:
        from .campaign.literature import discover

        for query in dict.fromkeys(public):
            try:
                found = discover(query, 12)["results"]
                rows.extend(
                    dict(
                        title=r["title"],
                        url=r["url"],
                        origin=r["doi"],
                        text="",
                        lookup=query,
                        provider="crossref",
                        has_update_metadata=r["has_update_metadata"],
                        update_links=r.get("update_links", []),
                    )
                    for r in found
                )
                log.append(dict(query=query, returned=len(found)))
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                IndexError,
            ) as err:
                log.append(dict(query=query, error=type(err).__name__))
    return rows, log


def group(rows, reviewed):
    # A paper, preprint and repository can be the same experiment. Merge transitively.
    parents = {}

    def root(k):
        parents.setdefault(k, k)
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    def connect(row, ledger=False):
        alias = "origin:" + key(row["origin"])
        url = "url:" + address(row["url"], ledger=ledger)
        parents[root(url)] = root(alias)
        if "pubmed" in row:
            if not isinstance(row["pubmed"], str) or not re.fullmatch(
                "[1-9][0-9]{0,9}", row["pubmed"]
            ):
                raise ValueError("Invalid PubMed number")
            parents[root("origin:pmc:med/" + row["pubmed"])] = root(alias)
        return alias

    seen = [connect(r, True) for r in reviewed if r["status"] in ("primary", "counter")]
    pending = []
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("text", ""), str):
            raise ValueError("Invalid source row")
        key(r["title"])
        strings(r, "traits")
        strings(r, "references")
        for field in ("provider", "cited_by", "lookup"):
            if field in r:
                key(r[field])
        pending.append((connect(r), r))
    known = {root(k) for k in seen}
    # First remove exact reads. Another version may change the result, so keep
    # it visible even if the canonical record has already been reviewed.
    unread = [(k, r) for k, r in pending if root(k) not in known]
    for k, r in unread:
        if r.get("provider") == "datacite":
            for related in strings(r, "versions"):
                if not re.fullmatch(r"10\.\d{4,9}/[a-z0-9._();:+/-]{1,180}", related):
                    raise ValueError("Invalid version DOI")
                parents[root("origin:" + related)] = root(k)
    groups = {}
    for k, r in unread:
        groups.setdefault(root(k), []).append(r)
    return list(groups.values()), len(known)


def bridges(titles, bodies, lanes, seeds):
    """Two-hop leads without topic overlap. Preserve both the seed and pivot terms."""
    from collections import Counter
    import math

    def terms(text):
        return set(
            re.findall(r"[^\W\d_]{4,}", unicodedata.normalize("NFKC", text).casefold())
        )

    used = terms(" ".join(lanes.values()))
    topic = terms(lanes["direct"])
    if not topic or not seeds:
        return {}
    docs = [terms(a + " " + b) for a, b in zip(titles, bodies)]
    df = Counter(t for doc in docs for t in doc)
    pivots = {
        i: {t for t in docs[i] - used if 2 <= df[t] <= max(2, len(docs) // 5)}
        for i in seeds
    }
    scores = {}
    for i, doc in enumerate(docs):
        if i in seeds or doc & topic:
            continue
        for anchor, words in pivots.items():
            shared = sorted(doc & words, key=lambda t: (df[t], t))[:5]
            if len(shared) < 2:
                continue
            weight = sum(math.log((len(docs) + 1) / df[t]) for t in shared)
            if i not in scores or weight > scores[i][0]:
                scores[i] = (weight, anchor, shared)
    return {i: scores[i][1:] for i in sorted(scores, key=lambda i: -scores[i][0])}


def rank(groups, lanes, traits, reviewed, encoder, device, limit, route):
    titles = [
        " ".join(dict.fromkeys(r["title"] for r in g if not r.get("title_missing")))
        or g[0]["title"]
        for g in groups
    ]
    bodies = [" ".join(dict.fromkeys(r.get("text", "") for r in g)) for g in groups]
    vectors = None
    qs = list(lanes.values())
    if encoder:
        from .local_encoder import load

        started = time.perf_counter()
        encode = load(encoder, device)
        vectors = encode(
            [(a + " " + b).strip() for a, b in zip(titles, bodies)]
        ), encode(qs)
        elapsed = time.perf_counter() - started
    paths, times = literature.retrieve(
        titles, bodies, qs, vectors=vectors, depth=max(50, limit)
    )
    if encoder:
        times["encode"] = elapsed
    orders = {lane: seq for lane, seq in zip(lanes, paths[route])}
    anchors = {
        key(r["origin"]) for r in reviewed if r["status"] in ("primary", "counter")
    }
    links = []
    matches = []
    for g in groups:
        links.append(
            sorted(set.union(*(strings(r, "references") for r in g)) & anchors)
        )
        matches.append(sorted(set.union(*(strings(r, "traits") for r in g)) & traits))
    constant = set.intersection(*map(set, matches)) if len(groups) > 1 else set()
    absent = traits.difference(*matches)
    informative = [sorted(set(row) - constant) for row in matches]
    graph = [
        {key(r["cited_by"]) for r in g if r.get("cited_by")}
        | set.union(
            *(strings(r, "references") for r in g if r.get("provider") == "citing"),
            set(),
        )
        for g in groups
    ]
    for label, rows in [
        ("citations", links),
        ("data_traits", informative),
        ("citation_walk", graph),
    ]:
        if any(rows):
            orders[label] = sorted(
                (i for i, v in enumerate(rows) if v), key=lambda i: -len(rows[i])
            )
    seeds = list(dict.fromkeys(paths["words"][0][:3] + paths["words"][2][:3]))
    via = bridges(titles, bodies, lanes, seeds)
    if via:
        orders["unexpected"] = list(via)
    # Give disagreement and neighboring fields a turn even when direct results dominate.
    selected = {}
    for depth in range(max(map(len, orders.values()))):
        for lane, order in orders.items():
            if depth < len(order) and len(selected) < limit:
                selected.setdefault(order[depth], lane)
        if len(selected) == limit:
            break

    def item(i, lane):
        g = groups[i]
        ranks = {k: v.index(i) + 1 for k, v in orders.items() if i in v}
        return dict(
            lane=lane,
            ranks=ranks,
            title=next(
                (r["title"] for r in g if not r.get("title_missing")), g[0]["title"]
            ),
            needs_title=all(r.get("title_missing") for r in g),
            follows=sorted(graph[i]),
            pubmed_ids=sorted({r["pubmed"] for r in g if "pubmed" in r}),
            via_terms=(
                dict(seed=groups[via[i][0]][0]["url"], terms=via[i][1])
                if i in via
                else None
            ),
            origin=g[0]["origin"],
            providers=sorted({r.get("provider", "local") for r in g}),
            version_links=sorted({
                v for r in g if r.get("provider") == "datacite"
                for v in strings(r, "versions")
            }),
            cited_by=sorted({r["cited_by"] for r in g if r.get("cited_by")}),
            via_public_queries=list(
                dict.fromkeys(r["lookup"] for r in g if r.get("lookup"))
            ),
            urls=list(dict.fromkeys(r["url"] for r in g)),
            matched_traits=matches[i],
            cites_reviewed=links[i],
            check_updates=any(r.get("has_update_metadata") for r in g),
        )

    extras = {}
    for label, lists in paths.items():
        first = next(
            (i for seq in lists for i in seq[:limit] if i not in selected), None
        )
        if first is not None:
            extras[label] = groups[first][0]["url"]
    provider_check = {}
    for lane, order in orders.items():
        shortlist = order[:limit]
        channels = [{r.get("provider", "local") for r in groups[i]} for i in shortlist]
        all_channels = sorted(set().union(*channels))
        provider_check[lane] = dict(
            candidates=len(shortlist),
            unique_to={
                provider: sum(s == {provider} for s in channels)
                for provider in all_channels
            },
            next_step=(
                "Rephrase or change indexes"
                if not shortlist
                else (
                    "Look for independent evidence before generalizing"
                    if len(shortlist) == 1 or len(all_channels) == 1
                    else "Check for shared studies across indexes"
                )
            ),
        )
    return dict(
        route=route,
        queue=[item(i, lane) for i, lane in selected.items()],
        provider_check=provider_check,
        unrepresented=[k for k in orders if k not in selected.values()],
        alternate_leads_outside_budget=extras,
        trait_audit=dict(
            absent=sorted(absent),
            shared_by_all=sorted(constant),
            warning=(
                "Check that metadata belongs to the individual item before using it for ranking."
                if constant
                else None
            ),
        ),
        seconds=times,
    )


def run(args):
    spec, reviewed, head = fieldwork.load(args.folder)
    if args.expect and args.expect != head:
        raise ValueError("Research receipt changed")
    if spec["mode"] not in ("open", "offline"):
        raise ValueError("No external material in a blind attempt")
    if not 1 <= args.limit <= 200:
        raise ValueError("Choose a reading budget from 1 to 200")
    brief = json.loads(args.brief.read_bytes())
    lanes = questions(spec["topic"], brief)
    traits = strings(brief, "traits")
    if args.route in ("hybrid", "dense") and not args.encoder:
        raise ValueError("This route requires a local encoder")
    route = args.route or ("hybrid" if args.encoder else "words")
    digest = getattr(args, "expect_sources", None)
    if digest and args.public:
        raise ValueError("Verify a fixed catalog without public calls")
    rows, log = collect(spec["mode"], args.public, args.catalog)
    if digest and fieldwork.checksum(rows) != digest:
        raise ValueError("Source snapshot changed")
    groups, seen = group(rows, reviewed)
    if args.save_catalog:
        with args.save_catalog.open("x", encoding="utf-8") as f:
            for source in rows:
                f.write(json.dumps(source, ensure_ascii=False, allow_nan=False) + "\n")
    title_map = {}
    for source in rows:
        title_map.setdefault(key(source["title"]), set()).add(key(source["origin"]))
    anchors = {
        key(r["origin"]) for r in reviewed if r["status"] in ("primary", "counter")
    }
    available = {key(r["origin"]) for r in rows}
    references = set().union(
        *(strings(r, "references") for r in rows if key(r["origin"]) in anchors)
    )

    result = dict(
        route=route,
        ledger=head,
        possible_reprints=[sorted(s) for s in title_map.values() if len(s) > 1],
        backward_candidates=sorted((references & available) - anchors),
        missing_references=sorted(references - available - anchors),
        reviewed_families=seen,
        input_rows=len(rows),
        unread_families=len(groups),
        brief_digest=fieldwork.checksum(brief),
        sources_digest=fieldwork.checksum(rows),
        crossref=log,
        update_alerts=notices.alerts(rows),
        local_questions=lanes,
        transfer_checks=brief["transfers"],
        missing_channels=fieldwork.audit(args.folder, head)["unvisited"],
        queue=[],
        unrepresented=list(lanes),
        scope="Unreviewed leads only. Verify each claim and its original comparator.",
    )
    if groups:
        result.update(
            rank(
                groups,
                lanes,
                traits,
                reviewed,
                args.encoder,
                args.device,
                args.limit,
                route,
            )
        )
    result["queue_digest"] = sha256(
        json.dumps(result["queue"], sort_keys=True).encode()
    ).hexdigest()
    return result
