"""Collect unreviewed metadata from named public services for local reading."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
from time import monotonic
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import build_opener, HTTPRedirectHandler, Request

from . import fieldwork, notices
from .explore import address, key, group, validate_public


SERVICES = {
    "citing": "https://www.ebi.ac.uk/europepmc/webservices/rest/MED/",
    "wiki-ru": "https://ru.wikipedia.org/w/rest.php/v1/search/page",
    "work": "https://api.crossref.org/works/",
    "crossref": "https://api.crossref.org/works",
    "references": "https://api.crossref.org/works/",
    "datacite": "https://api.datacite.org/dois",
    "europepmc": "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
    "github": "https://api.github.com/search/repositories",
    "stats": "https://api.stackexchange.com/2.3/search/advanced",
    "wikipedia": "https://en.wikipedia.org/w/rest.php/v1/search/page",
}
MAX_BYTES = 3_000_000


def register(actions):
    p = actions.add_parser(
        "gather", help="Save an offline reading catalog from explicit public searches"
    )
    p.add_argument("folder", type=Path)
    p.add_argument(
        "output", type=Path, help="New private directory for catalog and receipt"
    )
    p.add_argument(
        "--query",
        action="append",
        nargs=2,
        metavar=("SERVICE", "PUBLIC_TERMS"),
        default=[],
        help="Repeat for each service and query. Services include "
        + ", ".join(SERVICES),
    )
    p.add_argument(
        "--include",
        type=Path,
        action="append",
        default=[],
        help="Existing permitted local JSONL leads",
    )
    p.add_argument("--per-query", type=int, default=10)
    p.add_argument("--expect")
    p.add_argument(
        "--reuse",
        nargs=2,
        metavar=("SNAPSHOT", "RECEIPT_SHA256"),
        help="Carry a pinned reading set forward and skip completed lookups",
    )


def doi(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"10\.\d{4,9}/[A-Za-z0-9._();:+/-]{1,180}", value
    ):
        raise ValueError("Expected a plain DOI")
    return value.casefold()


def endpoint(service, q, n):
    if service not in SERVICES:
        raise ValueError("Choose a supported service")
    if service == "citing":
        if not re.fullmatch(r"[1-9][0-9]{0,9}", q):
            raise ValueError("Supply the public PubMed number for a forward search")
        return (
            SERVICES[service]
            + q
            + "/citations?"
            + urlencode({"format": "json", "pageSize": n})
        )
    if service in ("work", "references"):
        return SERVICES[service] + quote(doi(q), safe="")
    validate_public([q])
    params = {
        "crossref": {
            "query.bibliographic": q,
            "rows": n,
            "select": "DOI,title,type,published,update-to,updated-by",
        },
        "datacite": {"query": q, "page[size]": n, "resource-type-id": "dataset"},
        "europepmc": {
            "query": q,
            "format": "json",
            "pageSize": n,
            "resultType": "lite",
        },
        "github": {"q": q, "per_page": n},
        "stats": {"q": q, "site": "stats", "sort": "relevance", "pagesize": n},
        "wikipedia": {"q": q, "limit": n},
        "wiki-ru": {"q": q, "limit": n},
    }[service]
    return SERVICES[service] + "?" + urlencode(params)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch(url):
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "RigorML-Research/1.0 (https://github.com/moti4k/RigorML)",
        },
    )
    with build_opener(NoRedirect()).open(request, timeout=12) as response:
        body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise ValueError("Response exceeds the metadata size limit")
    return json.loads(body), sha256(body).hexdigest()


def clean(text):
    if not isinstance(text, str):
        raise ValueError("Invalid metadata")
    return " ".join(unescape(re.sub(r"<[^>]*>", " ", text)).split())[:700]


def entries(service, payload):
    if service == "crossref":
        return payload["message"]["items"]
    if service == "references":
        return payload["message"].get("reference", [])
    if service == "datacite":
        return payload["data"]
    if service == "europepmc":
        return payload["resultList"]["result"]
    if service in ("wikipedia", "wiki-ru"):
        return payload["pages"]
    if service == "citing":
        return (
            [] if payload.get("hitCount") == 0 else payload["citationList"]["citation"]
        )
    if service == "work":
        return [payload["message"]]
    return payload["items"]


def parse(service, item, q):
    extra = {}
    if service in ("crossref", "work"):
        origin = doi(item["DOI"])
        title = item["title"][0]
        extra.update(kind=item["type"], **notices.metadata(item))
    elif service == "references":
        origin = doi(item["DOI"])
        title = item.get("article-title") or item.get("volume-title") or origin
        extra.update(cited_by=doi(q), title_missing=title == origin)
    elif service == "datacite":
        origin = doi(item["id"])
        attr = item["attributes"]
        title = attr["titles"][0]["title"]
        versions = set()
        relations = attr.get("relatedIdentifiers")
        for link in relations if isinstance(relations, list) else []:
            if (
                isinstance(link, dict)
                and link.get("relatedIdentifierType") == "DOI"
                and link.get("relationType") in (
                    "HasVersion", "IsVersionOf", "IsNewVersionOf", "IsPreviousVersionOf"
                )
            ):
                try:
                    versions.add(doi(link.get("relatedIdentifier")))
                except ValueError:
                    continue
        extra.update(kind=attr["types"]["resourceTypeGeneral"], versions=sorted(versions))
    elif service in ("europepmc", "citing"):
        title = item["title"]
        if service == "citing":
            extra["references"] = ["pmc:MED/" + q]
        if item.get("source") == "MED" and re.fullmatch(
            r"[1-9][0-9]{0,9}", str(item.get("id"))
        ):
            extra["pubmed"] = str(item["id"])
        if item.get("doi"):
            origin = doi(item["doi"])
        else:
            src, id_ = item["source"], item["id"]
            if not re.fullmatch("[A-Z]+", src) or not re.fullmatch(
                "[a-zA-Z0-9_-]+", id_
            ):
                raise ValueError("Invalid literature ID")
            origin = f"pmc:{src}/{id_}"
            extra["url"] = f"https://europepmc.org/article/{src}/{id_}"
        extra.update(kind="article", open_access_flag=item.get("isOpenAccess"))
    elif service == "github":
        title = item["full_name"]
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+", title) or ".." in title:
            raise ValueError("Invalid repository name")
        origin = "github:" + title.casefold()
        extra.update(
            url="https://github.com/" + title,
            kind="repository",
            license_hint=(item.get("license") or {}).get("spdx_id"),
            updated=item.get("pushed_at"),
        )
    elif service == "stats":
        title = item["title"]
        number = int(item["question_id"])
        origin = f"stats:{number}"
        extra.update(
            url=f"https://stats.stackexchange.com/questions/{number}", kind="discussion"
        )
    elif service in ("wikipedia", "wiki-ru"):
        lang = "en" if service == "wikipedia" else "ru"
        title = item["title"]
        origin = lang + "wiki:" + str(int(item["id"]))
        extra.update(
            url=f"https://{lang}.wikipedia.org/wiki/" + quote(item["key"], safe=""),
            kind="orientation",
        )
    else:
        raise ValueError("Unknown metadata format")
    title = clean(title)
    key(title)
    url = extra.pop("url", None) or "https://doi.org/" + quote(origin, safe="/")
    address(url)
    return dict(
        origin=origin, title=title, url=url, provider=service, lookup=q, **extra
    )


def lookup(service, q, n):
    start = monotonic()
    report = dict(
        provider=service,
        query=q,
        requested=n,
        at=datetime.now(timezone.utc).isoformat(),
    )
    rows = []
    try:
        payload, digest = fetch(endpoint(service, q, n))
        report["body_sha256"] = digest
        items = entries(service, payload)
        if not isinstance(items, list):
            raise ValueError("Invalid collection")
        if service in ("references", "work") and doi(payload["message"]["DOI"]) != doi(
            q
        ):
            raise ValueError("Citation seed changed")
        if service == "stats" and (
            payload.get("backoff") or payload.get("quota_remaining") == 0
        ):
            report["stop_provider"] = True
        seen = set()
        skipped = 0
        for item in items:
            try:
                row = parse(service, item, q)
            except (
                KeyError,
                ValueError,
                TypeError,
                IndexError,
                AttributeError,
                OverflowError,
            ):
                skipped += 1
                continue
            if row["origin"] not in seen:
                rows.append(row)
                seen.add(row["origin"])
            if len(rows) == n:
                break
        report.update(
            status="leads" if rows else ("unusable" if items else "empty"),
            skipped=skipped,
        )
    except HTTPError as exc:
        report.update(
            status="unavailable", http=exc.code, stop_provider=exc.code in (403, 429)
        )
    except (
        OSError,
        HTTPException,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
    ) as exc:
        report.update(status="unavailable", reason=type(exc).__name__)
    report.update(returned=len(rows), seconds=monotonic() - start)
    return rows, report


def prior(folder, expected):
    raw = (folder / "receipt.json").read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Prior search receipt changed")
    receipt = json.loads(raw)
    with (folder / "catalog.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema") != 1
        or fieldwork.checksum(rows) != receipt.get("sources_digest")
    ):
        raise ValueError("Prior catalog changed")
    return rows, receipt


def run(args):
    spec, reviewed, head = fieldwork.load(args.folder)
    if args.expect and args.expect != head:
        raise ValueError("Research receipt changed")
    if spec["mode"] == "blind" or (args.query and spec["mode"] != "open"):
        raise ValueError("Research boundary forbids this operation")
    if (
        not 1 <= args.per_query <= 20
        or len(args.query) > 24
        or not (args.query or args.include or args.reuse)
    ):
        raise ValueError(
            "Use a local catalog or up to 24 queries and 1 to 20 results each"
        )
    queries = list(dict.fromkeys(tuple(x) for x in args.query))
    for service, q in queries:
        endpoint(service, q, args.per_query)
    rows = []
    cached = {}
    stopped = set()
    if args.reuse:
        rows, prior_receipt = prior(Path(args.reuse[0]), args.reuse[1])
        stopped.update(prior_receipt.get("paused_services", []))
        for r in prior_receipt.get("completed", prior_receipt["requests"]):
            if r["status"] in ("leads", "empty"):
                cached[(r["provider"], r["query"], r["requested"])] = r
    for path in args.include:
        with path.open(encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    previous, _ = group(rows, reviewed)
    local_count = len(rows)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    logs = []
    for service, q in queries:
        signature = (service, q, args.per_query)
        if signature in cached:
            previous_log = cached[signature]
            logs.append(
                dict(
                    provider=service,
                    query=q,
                    status="reused",
                    returned=previous_log["returned"],
                    at=previous_log["at"],
                    seconds=0,
                )
            )
            continue
        if service in stopped:
            logs.append(dict(provider=service, query=q, status="backoff", returned=0))
            continue
        additions, log = lookup(service, q, args.per_query)
        if log["status"] in ("leads", "empty"):
            cached[signature] = log
        rows.extend(additions)
        logs.append(log)
        if log.get("stop_provider"):
            stopped.add(service)
            stopped.update(
                k
                for k in SERVICES
                if SERVICES[k].split("/")[2] == SERVICES[service].split("/")[2]
            )
    groups, seen = group(rows, reviewed)
    families = Counter()
    unique = Counter()
    for family in groups:
        suppliers = {r.get("provider", "local") for r in family}
        families.update(suppliers)
        if len(suppliers) == 1:
            unique.update(suppliers)
    summary = dict(
        schema=1,
        ledger=head,
        local_rows=local_count,
        rows=len(rows),
        reviewed_families=seen,
        unread_families=len(groups),
        prior_unread_families=len(previous),
        unread_by_provider={
            name: dict(seen=count, only_here=unique[name])
            for name, count in families.items()
        },
        providers=dict(Counter(r.get("provider", "local") for r in rows)),
        update_alerts=notices.alerts(rows),
        requests=logs,
        paused_services=sorted(stopped),
        prior_digest=args.reuse[1] if args.reuse else None,
        completed=list(cached.values()),
        sources_digest=fieldwork.checksum(rows),
        scope="Unreviewed metadata only. Inspect original work, independence, date and rights before use.",
    )
    with (args.output / "catalog.jsonl").open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    fieldwork.write(args.output / "receipt.json", summary)
    return dict(
        summary,
        receipt_sha256=sha256((args.output / "receipt.json").read_bytes()).hexdigest(),
    )
