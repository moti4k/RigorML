"""Look up dataset metadata for an explicit, public query. Never follow result URLs."""

import json
import re
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


def lookup(topic):
    """Only take a public topic. Never infer terms from a card, local file or model errors."""
    if (
        not isinstance(topic, str)
        or not re.fullmatch(r"[\w .-]{3,120}", topic)
        or len(topic.strip()) < 3
        or re.search(r"(?i)(?:kgat_|sk-|ghp_|github_pat_|akIA|\w{32,})", topic)
    ):
        raise ValueError(
            "Provide short public terms without paths, identifiers, line breaks or credentials"
        )
    params = {
        "query": 'titles.title:"' + " ".join(topic.split()) + '"',
        "resource-type-id": "dataset",
        "page[size]": 15,
        "fields[dois]": "titles,publisher,publicationYear,types,rightsList",
    }
    request = Request(
        "https://api.datacite.org/dois?" + urlencode(params),
        headers={
            "User-Agent": "RigorML public dataset discovery",
            "Accept": "application/vnd.api+json",
        },
    )
    out = dict(
        provider="DataCite",
        items=[],
        note="Unreviewed metadata. Check dataset versions, scope, permitted use, coverage and first availability with the publisher.",
    )
    try:
        with urlopen(request, timeout=10) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("Response too large")
        records = json.loads(raw)["data"]
        if not isinstance(records, list):
            raise ValueError("Invalid metadata")
    except (OSError, ValueError, TypeError, KeyError) as err:
        return dict(out, status="unavailable", reason=type(err).__name__)
    seen = set()
    for rec in records[:15]:
        try:
            a = rec["attributes"]
            doi = rec["id"].lower()
            name = " ".join(a["titles"][0]["title"].split())
            publisher = " ".join(a["publisher"].split())
            if (
                a["types"]["resourceTypeGeneral"] != "Dataset"
                or not name
                or not re.fullmatch(r"10\.\d{4,9}/[^\s?#]{1,200}", doi)
            ):
                continue
            key = (name.casefold(), publisher.casefold())
            if key in seen:
                continue
            rights = [
                r["rightsIdentifier"]
                for r in a.get("rightsList", [])
                if isinstance(r, dict) and isinstance(r.get("rightsIdentifier"), str)
            ]
            year = a.get("publicationYear")
            out["items"].append(
                dict(
                    title=name[:300],
                    publisher=publisher[:100],
                    year=year if type(year) is int else None,
                    doi=doi,
                    url="https://doi.org/" + quote(doi),
                    license_hints=[s[:80] for s in rights[:3]],
                    rights="unknown",
                )
            )
            seen.add(key)
            if len(seen) == 5:
                break
        except (ValueError, TypeError, KeyError, AttributeError, IndexError):
            continue
    return dict(out, status="unreviewed" if seen else "empty")
