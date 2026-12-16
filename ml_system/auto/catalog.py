"""Track evidence revisions locally without conflating claims with independent sources."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urldefrag


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def reference(locator, root):
    """Treat changes in a pinned commit as revisions of the same path."""
    match = re.fullmatch(
        r"https://github.com/([^/]+/[^/]+)/blob/([0-9a-f]{40})/(.+)", locator
    )
    if match:
        repo, commit, file = match.groups()
        return "github:" + repo.lower() + "/" + file, commit
    paper = re.fullmatch(
        r"https?://arxiv.org/(?:abs|pdf)/(\d{4}\.\d+)(v\d+)?(?:\.pdf)?", locator
    )
    if paper:
        return "arxiv:" + paper[1], paper[2]
    if root is not None and locator.startswith("benchmarks/"):
        path = (root / locator).resolve()
        if path.is_relative_to(root.resolve() / "benchmarks") and path.is_file():
            with path.open("rb") as f:
                return locator, hashlib.file_digest(f, "sha256").hexdigest()
    return locator, None


def entry(row, revision=None, rights=None, *, root=None):
    """Preserve distinct observations from one document without counting it twice."""
    locator = urldefrag(row["source"])[0]
    if not locator or not row["id"] or not row["kind"]:
        raise ValueError("Empty evidence identity")
    locator, embedded = reference(locator, root)
    if revision is None:
        revision = embedded
    if row["kind"] == "notebook":
        locator = "normalized:" + row["normalized_sha256"]
        revision = row["source_sha256"]
    elif "locator" in row:
        # A specific excerpt digest cannot attest to the whole linked document.
        revision = [revision, row["locator"][-1]]
    return dict(
        group=row["kind"],
        source=digest(locator),
        content=digest(row),
        version=digest(revision) if revision else None,
        rights=digest(rights) if rights else None,
    )


def assemble(rows):
    entries = {}
    for key, record in rows:
        if key in entries and entries[key] != record:
            raise ValueError("Conflicting evidence id " + key)
        entries[key] = record
    return dict(schema=1, entries=entries)


def repo_note(r):
    check = r["license_check"]
    if check["scope"] != "repository" or check["status"] not in ("404", "observed"):
        raise ValueError("Unexpected license response")
    if check["status"] == "404":
        if r["license"] != "unknown" or any(
            k in check for k in ("path", "blob", "sha256")
        ):
            raise ValueError("Cannot infer rights from an absent response")
    elif not (
        check["path"]
        and re.fullmatch("[a-f0-9]{40}", check["blob"])
        and re.fullmatch("[a-f0-9]{64}", check["sha256"])
    ):
        raise ValueError("Incomplete license receipt")
    return [r["license"], check.get("path"), check.get("sha256")]


def implementation(row, projection=None):
    """Enrich a derived search entry only when its source and mechanism still match."""
    note = repo_note(row)
    record = {k: v for k, v in row.items() if k not in ("license", "license_check")}
    record.update(source=row["url"], kind="implementation")
    if note[0] == "NOASSERTION":
        # Track the file even though its classification cannot supply a rights hint.
        record["unclassified_notice"] = note[1:]
    if projection is not None:
        if (
            projection["id"] != "implementation:" + row["id"]
            or projection["source"] != row["url"]
            or projection["text"] != row["mechanism"]
            or projection["title"] != row["title"]
        ):
            raise ValueError("Inconsistent source projection")
        record["projection"] = projection
    return entry(
        record,
        [row["commit"], row["sha256"]],
        note if note[0] not in ("NOASSERTION", "unknown") else None,
    )


def entries():
    from .. import idea_sources, methods, papers
    from benchmarks.system.auto.lookup.tasks import manifest

    directory = Path(__file__).parent
    paper_map = papers.load()
    observed = json.loads((directory / "paper_listings.json").read_bytes())
    if set(observed) != set(paper_map):
        raise ValueError("Refresh the paper index for this snapshot")
    projections = {}
    for r in idea_sources.records():
        if r["id"].startswith("implementation:"):
            if r["id"] in projections:
                raise ValueError("Repeated implementation projection")
            projections[r["id"]] = r
        elif r["kind"] == "paper":
            paper = r["id"].partition(":")[2]
            evidence = observed[paper]
            if evidence["pinned_pdf"] != paper_map[paper]["sha256"]:
                raise ValueError("Changed PDF requires new listing review")
            yield (
                r["id"],
                entry(
                    r,
                    [evidence["pinned_pdf"], evidence["latest_seen"]],
                    evidence["listing_license"],
                ),
            )
        else:
            yield r["id"], entry(r, root=directory.parents[1])
    for r in methods.cards():
        if r["kind"] not in ("source", "stub"):
            continue
        key = "implementation:" + r["id"]
        yield key, implementation(r, projections.pop(key, None))
    if projections:
        raise ValueError("Search entry without a pinned implementation")
    for r in manifest():
        yield (
            "dataset:" + str(r["id"]),
            entry(dict(r, kind="dataset", source=r["link"]), r["sha256"], r["license"]),
        )


def check(doc):
    if doc.get("schema") != 1 or not isinstance(doc.get("entries"), dict):
        raise ValueError("Invalid snapshot")
    for k, r in doc["entries"].items():
        if not (
            isinstance(k, str)
            and k
            and isinstance(r, dict)
            and set(r) == {"source", "group", "version", "rights", "content"}
            and isinstance(r["group"], str)
            and r["group"]
        ):
            raise ValueError("Malformed catalog record")
        for field in ("version", "rights", "source", "content"):
            x = r[field]
            if field in ("version", "rights") and x is None:
                continue
            if not isinstance(x, str) or not re.fullmatch(r"[a-f0-9]{64}", x):
                raise ValueError("Malformed digest")
    return doc["entries"]


def summary(doc):
    rows = check(doc)
    groups = {}
    for name in sorted({r["group"] for r in rows.values()}):
        group = [r for r in rows.values() if r["group"] == name]
        groups[name] = dict(
            entries=len(group),
            distinct_sources=len({r["source"] for r in group}),
            version_hints=sum(bool(r["version"]) for r in group),
            rights_hints=sum(bool(r["rights"]) for r in group),
        )
    return dict(
        receipt=digest(doc),
        entries=len(rows),
        groups=groups,
        distinct_sources=len({r["source"] for r in rows.values()}),
        scope="License hints require review. Missing rights remain unknown. Content hashes cover local cards only.",
    )


def changes(before, after, expected):
    if digest(before) != expected:
        raise ValueError("Previous snapshot does not match its saved receipt")
    a, b = check(before), check(after)
    events = []
    for k in sorted(a.keys() | b.keys()):
        if k not in a:
            events.append(dict(id=k, event="add", group=b[k]["group"]))
        elif k not in b:
            events.append(dict(id=k, event="remove", group=a[k]["group"]))
        elif a[k] != b[k]:
            fields = sorted(f for f in a[k] if a[k][f] != b[k][f])
            events.append(
                dict(id=k, event="change", group=b[k]["group"], fields=fields)
            )
    return dict(
        previous=expected,
        counts=dict(Counter(r["event"] for r in events)),
        events=events,
    )


def bind(cmds):
    p = cmds.add_parser(
        "catalog", help="Audit source identity, revisions and license hints offline"
    )
    p.add_argument("--save", type=Path)
    p.add_argument(
        "--programs",
        action="store_true",
        help="Also audit the larger notebook collection separately",
    )
    p.add_argument("--previous", type=Path)
    p.add_argument("--expect")


def main(a):
    if bool(a.previous) != bool(a.expect):
        raise ValueError("Use --previous with its separate --expect receipt")
    doc = assemble(entries())
    out = summary(doc)
    if a.programs:
        from ..campaign.expanded import Expanded
        from .programs import audit

        out["program_archive"] = audit(Expanded())
    if a.previous:
        out["delta"] = changes(json.loads(a.previous.read_bytes()), doc, a.expect)
    if a.save:
        with a.save.open("x", encoding="utf-8") as f:
            json.dump(doc, f, sort_keys=True, allow_nan=False)
    print(json.dumps(out, indent=2, sort_keys=True))
