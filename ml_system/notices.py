"""Crossref update links are directional. A notice and its subject are different works."""

import re


def _identifier(value):
    if isinstance(value, str) and re.fullmatch(
        r"10\.\d{4,9}/[A-Za-z0-9._();:+/-]{1,180}", value
    ):
        return value.casefold()
    return None


def metadata(work):
    edges = []
    for field in ("updated-by", "update-to"):
        items = work.get(field, [])
        if not isinstance(items, list):
            items = [{}]
        for item in items:
            if not isinstance(item, dict):
                item = {}
            kind = item.get("type")
            source = item.get("source")
            edges.append(
                dict(
                    direction=field,
                    doi=_identifier(item.get("DOI")),
                    kind=(
                        kind.casefold()
                        if isinstance(kind, str)
                        and re.fullmatch("[a-zA-Z -]{1,64}", kind)
                        else "unknown"
                    ),
                    source=(
                        source
                        if source in ("publisher", "retraction-watch")
                        else "unknown"
                    ),
                )
            )
    return dict(has_update_metadata=bool(edges), update_links=edges)


def alerts(rows):
    """Scan even previously read leads. Preserve uncertainty and conflicting records."""
    found = {}
    for row in rows:
        origin = _identifier(row.get("origin"))
        if not origin or not row.get("has_update_metadata"):
            continue
        links = row.get("update_links")
        for link in (links if isinstance(links, list) and links else [{}]):
            if not isinstance(link, dict):
                link = {}
            direction = link.get("direction")
            other = _identifier(link.get("doi"))
            if direction == "updated-by":
                subject, notice = origin, other
            elif direction == "update-to":
                subject, notice = other, origin
            else:
                subject, notice = None, None
            kind = link.get("kind")
            if not isinstance(kind, str) or not re.fullmatch("[a-z -]{1,64}", kind):
                kind = "unknown"
            k = (subject, notice, kind, origin if not (subject or notice) else None)
            entry = found.setdefault(
                k,
                dict(
                    subject=subject,
                    notice=notice,
                    kind=kind,
                    action=(
                        "hold_for_review"
                        if kind
                        in (
                            "retraction",
                            "withdrawal",
                            "removal",
                            "expression of concern",
                            "expression-of-concern",
                        )
                        else "inspect_notice"
                    ),
                    records=[],
                    sources=[],
                ),
            )
            source = link.get("source")
            if source not in ("publisher", "retraction-watch"):
                source = "unknown"
            if source not in entry["sources"]:
                entry["sources"].append(source)
            if origin not in entry["records"]:
                entry["records"].append(origin)
    return list(found.values())
