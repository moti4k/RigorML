"""Build a self-contained HTML explorer for public code paths and author reports."""
import argparse
import json
from pathlib import Path

from . import effects
from .notebooks import link, scope
from .expanded import Expanded


def dataset(catalog, *, exclude=(), contest=None):
    """Include the author cohort by default or all programs tagged to one requested contest."""
    rows = []
    hidden = catalog._hidden(exclude)
    wanted = catalog.contests.get(scope(contest), set()) if contest else None
    for i, (key, _, _, tags, authors) in enumerate(catalog.rows):
        if i in hidden or (i not in wanted if contest else not authors):
            continue
        row = catalog.get(key)
        src = row["canonical"]
        matches = [dict(r=s["ranks"], url=link(s), direct="version" in s, tags=s["contests"])
                   for s in (src, *row["matches"]) if "ranks" in s and
                   (not contest or scope(contest) in map(scope, s["contests"]))]
        rows.append(dict(id=key, tags=tags, url=row["url"], matches=matches,
                         source=src["contests"], form=row["format"], sites=row["steps"], edges=row["edges"]))
    reports = effects.search(exclude=exclude, contest=contest, limit=10000)
    if not rows and not reports:
        raise ValueError("No matching material. Check the competition slug and exclusions.")
    return dict(programs=rows, reports=reports, cohort="contest" if contest else "ranked")


def render(data, language="en"):
    page = Path(__file__).with_name("atlas.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", r"\u003c")
    return page.replace('lang="en"', 'lang="ru"' if language == "ru" else 'lang="en"').replace(
        "/* INSERT RECORDS */", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New HTML file")
    parser.add_argument("--language", choices=["en", "ru"], default="en")
    parser.add_argument("--contest", help="Export all tagged programs for one competition")
    parser.add_argument("--exclude", action="append", default=[], help="Remove a contest before serialization")
    args = parser.parse_args()
    try:
        data = dataset(Expanded(), exclude=args.exclude, contest=args.contest)
        with args.out.open("x", encoding="utf-8") as file:
            file.write(render(data, args.language))
        print(json.dumps(dict(programs=len(data["programs"]), reports=len(data["reports"]))))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
