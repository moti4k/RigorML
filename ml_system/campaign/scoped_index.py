"""Protected drill-down commands over the frozen research index."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

from . import research_index as index
from .research_index import evidence_for, held_source_identities


def _allowed_evidence(db, excluded, held):
    for row in db.execute("select id,contest,url,json_extract(body,'$.source_sha256') as digest from evidence"):
        if row["contest"] not in excluded and row["url"] not in held[0] and row["digest"] not in held[1]:
            yield row["id"]


def details(db, key, *, exclude=()):
    db.row_factory = sqlite3.Row
    row = db.execute("select * from method where id=?", (key,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown method: {key}")
    info = dict(row)
    info["guide"] = json.loads(info.pop("body"))
    excluded = set(exclude)
    held = held_source_identities(db, excluded)
    allowed = set(_allowed_evidence(db, excluded, held)) if excluded else None
    ids = {x[0] for x in db.execute("select evidence from method_evidence where method=?", (key,))}
    if excluded and (excluded.intersection(info["guide"].get("competitions", ())) or
                     (key.startswith("idea:") and ids - allowed) or not ids.intersection(allowed)):
        raise ValueError("Method depends on excluded evidence")
    info["sources"] = evidence_for(db, key, excluded, 12, held=held)
    info["source_count"] = len(ids if allowed is None else ids & allowed)
    info["transitions"] = [dict(edge) for edge in db.execute(
        """select * from transition where source=? or destination=? order by pipeline,source,destination,evidence""",
        (key, key)) if allowed is None or edge["evidence"] in allowed]
    return info


def pipeline(db, slug, rank, *, exclude=()):
    db.row_factory = sqlite3.Row
    excluded = set(exclude)
    if slug in excluded:
        raise ValueError("Excluded pipeline")
    if excluded:
        allowed = set(_allowed_evidence(db, excluded, held_source_identities(db, excluded)))
        ids = {r[0] for r in db.execute("select id from evidence where contest=? and rank=?", (slug, rank))}
        if ids - allowed:
            raise ValueError("Pipeline shares a restricted source")
    return {"contest": slug, "rank": rank, "nodes": [json.loads(row[0]) for row in db.execute(
        "select body from evidence where contest=? and rank=? and kind like 'ranked_%' order by id", (slug, rank))],
        "transitions": [dict(row) for row in db.execute(
            "select * from transition where pipeline=? order by source,destination", (f"{slug}/{rank}",))]}


def main():
    args = sys.argv[1:]
    action = next((v for v in (args[2:] if args[:1] == ["--db"] else args) if not v.startswith("--db=")), None)
    if action not in {"method", "pipeline"}:
        return index.main()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=index.DEFAULT)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("method", "pipeline"):
        cmd = commands.add_parser(name)
        cmd.add_argument("key")
        if name == "pipeline":
            cmd.add_argument("rank", type=int, choices=range(1, 11))
        cmd.add_argument("--exclude", action="append", default=[])
    args = parser.parse_args()
    with index.materialize(args.db) as database, closing(index.connect(database)) as db:
        if action == "method":
            data = details(db, args.key, exclude=args.exclude)
        else:
            data = pipeline(db, args.key, args.rank, exclude=args.exclude)
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
