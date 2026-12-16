"""Rebuild the ranked primary index from the four pinned Meta Kaggle tables.

Use only author-topic links from verified final boards. Preserve the separate
C107 community directory. No text from posts or downloaded notebooks is exported.
"""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import tempfile

from ml_system.campaign.ranked_sources import build, normal_text, rows, TOPIC
from ml_system.campaign.harvest import RESTRICTED

ROOT = Path(__file__).with_name("solutions")
ARCHIVE = "7e167ac29e205d2c017834b0aaf61bea11fc0e43a41f7f20e54c9f45577cb170"
CAUTION = re.compile(
    r"\b(?:fail(?:ed|ure)?|worse|drop(?:s|ped)?|hurt|didn['’]t|did not|no (?:gain|improvement)|"
    r"unsuccessful|overfit\w*|degraded|excluded|discarded|not used|doesn['’]t|abandon\w*|avoid(?:ed)?|rejected)\b",
    re.I,
)
LINK = re.compile(r"https?://\S+|www\.\S+", re.I)


def digest(s):
    return sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def patterns(data):
    return {
        r["method"]: re.compile(r"(?<!\w)(?:" + r["pattern"] + r")(?!\w)", re.I)
        for r in csv.DictReader(data.splitlines(), delimiter="\t")
    }


def locate(text, rules):
    result = {}
    for number, line in enumerate(text.splitlines(), 1):
        visible = LINK.sub(" ", line)
        for method, rule in rules.items():
            hit = rule.search(visible)
            if hit is None:
                continue
            warning = bool(
                CAUTION.search(visible[max(0, hit.start() - 100) : hit.end() + 100])
            )
            if method not in result or (warning and not result[method][2]):
                result[method] = [number, digest(line), warning]
    return result


def verify_contrasts(db, items):
    """Check all manual references against the release snapshot before export."""
    db.row_factory = sqlite3.Row
    seen = set()
    for item in items:
        key = (item["url"], item["method"], tuple(item["lines"]))
        if key in seen:
            raise ValueError("Duplicate comparison")
        seen.add(key)
        rows = db.execute(
            "select * from writeup where contest=? and url=? and rank=?",
            (item["contest"], item["url"], item["rank"]),
        ).fetchall()
        if (
            len(rows) != 1
            or not rows[0]["body"]
            or digest(rows[0]["body"]) != item["opener_sha256"]
        ):
            raise ValueError("Cannot verify opener")
        text = normal_text(rows[0]["body"], rows[0]["body_kind"]).splitlines()
        a, b = item["lines"]
        if (
            not 1 <= a <= b <= len(text)
            or digest("\n".join(text[a - 1 : b])) != item["span_sha256"]
        ):
            raise ValueError("Evidence range mismatch")
    return len(items)


def compile_index(db, titles, manifest, root=ROOT):
    raw = gzip.decompress((root / "register.json.gz").read_bytes())
    if digest(raw) != ARCHIVE:
        raise ValueError("Check C107 archive")
    base = json.loads(raw)
    methods = (root / "methods.tsv").read_text()
    if digest(methods) != base["methods"]:
        raise ValueError("Unexpected method library")
    rules = patterns(methods)
    prior = {r["url"]: r for r in base["rows"] if r["kind"] == "primary"}
    out = {}
    seen = set()
    counts = Counter()
    db.row_factory = sqlite3.Row
    for r in db.execute("select * from writeup order by topic"):
        if r["topic_status"] != "primary_text_available":
            counts["unavailable"] += 1
            continue
        slug, rank, url = r["contest"], r["rank"], r["url"]
        title = titles[slug]
        if RESTRICTED.search(slug + " " + title):
            continue
        txt = normal_text(r["body"], r["body_kind"])
        old = json.loads(r["draft"])
        if (
            digest(txt) != r["text_sha256"]
            or digest(txt) != old["text_sha256"]
            or digest(r["body"]) != r["body_sha256"]
            or url != TOPIC.format(slug=slug, topic=r["topic"])
            or not 1 <= rank <= 10
            or not r["first_post"]
            or url in out
        ):
            raise ValueError("Invalid source linkage")
        if not txt or r["text_sha256"] in seen:
            counts["duplicate_or_blank"] += 1
            continue
        seen.add(r["text_sha256"])
        hits = locate(txt, rules)
        if url in prior and (rank, slug) != (prior[url]["rank"], prior[url]["contest"]):
            raise ValueError("Changed rank or contest, review before indexing")
        counts["topics"] += 1
        counts["earlier_hits"] += bool(old["mentions"])
        counts["hits"] += bool(hits)
        counts["mentions"] += len(hits)
        counts["legacy_only"] += bool(old["mentions"] and not hits)
        counts["newly_matched"] += bool(hits and not old["mentions"])
        counts["new_topics"] += url not in prior
        counts["new_topic_mentions"] += len(hits) if url not in prior else 0
        out[url] = dict(
            contest=slug,
            rank=rank,
            url=url,
            title=title,
            kind="primary",
            methods=hits,
            team_id=r["team_id"],
            message=r["first_post"],
            opener=r["body_sha256"],
            text_hash=r["text_sha256"],
        )
    counts["retired_topics"] = len(prior.keys() - out.keys())
    for r in base["rows"]:
        if r["kind"] == "directory":
            if r["url"] in out:
                counts["superseded_links"] += 1
            else:
                out[r["url"]] = r
                counts["directory"] += 1
    counts["kaggle_contests"] = len({r["contest"] for r in out.values()})
    counts["kaggle_slots"] = len({(r["contest"], r["rank"]) for r in out.values()})
    return dict(
        base,
        version=2,
        source=manifest,
        archive=ARCHIVE,
        rows=list(out.values()),
        counts=dict(counts),
    )


def release(source, out):
    manifest = json.loads((ROOT / "meta-2431.json").read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "writeups.db"
        build(manifest, source, path)
        with rows(source, manifest, "Competitions", {"Slug", "Title"}) as table:
            titles = {r["Slug"]: r["Title"] for r in table}
        with sqlite3.connect(path) as db:
            verify_contrasts(
                db, json.loads((ROOT / "contrasts-2431.json").read_bytes())
            )
            index = compile_index(db, titles, manifest)
    raw = json.dumps(
        index, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    with out.open("xb") as f:
        f.write(gzip.compress(raw, mtime=0))
    print(digest(raw), index["counts"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    release(args.source, args.output)
