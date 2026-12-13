"""C107 source compiler. Keep first-post prose and downloaded code outside the checkout."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

from ml_system.campaign.harvest import RESTRICTED, SLUG
from ml_system.campaign.research_index import DEFAULT, materialize

ROOT = Path(__file__).with_name("solutions")
DIRECTORY = "32fd5cba5ea3e17802c56fd080f2b273b68f35c9"
SOURCE_SHA = "184d10bc7e0d8317626be3f85777afa396ee9a520d1713034d511ae0e7f6b9f6"
CAUTION = re.compile(r"\b(?:failed|worse|dropped|hurt|failed to|didn['’]t|did not|no gain|no improvement|"
                     r"unsuccessful|overfit|degraded|excluded|discarded|not used|doesn['’]t)\b", re.I)


def digest(x):
    return sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def compact(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def mentions(pattern, text):
    first = {}
    for number, line in enumerate(text.splitlines(), 1):
        for match in pattern.finditer(line):
            method = match.lastgroup.replace("_", "-")
            if method in first:
                continue
            context = line[max(0, match.start()-85):match.end()+85]
            first[method] = [number, digest(line), bool(CAUTION.search(context))]
    return first


def primary(source, rules, counts):
    posts = json.loads(source.read_bytes())
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(
        "(?P<" + r["method"].replace("-", "_") + ">" + r["pattern"] + ")" for r in rules) + r")(?!\w)", re.I)
    with materialize(DEFAULT) as db, sqlite3.connect(db) as con:
        titles = {slug: json.loads(body)["title"] for slug, body in con.execute("select slug,body from contest")}
        records = con.execute("select contest, rank, topic, url, draft from primary_writeup "
                              "where topic_status='primary_text_available' order by topic").fetchall()
    if len(records) != len(posts):
        raise ValueError("Incomplete primary record set")
    output = {}
    for slug, rank, topic, url, raw in records:
        rec, old = posts[str(topic)], json.loads(raw)
        if ((slug, rank, url) != (rec["contest"], rec["rank"], rec["url"])
                or digest(rec["text"]) != old["text_sha256"]):
            raise ValueError(f"Unmatched topic {topic}")
        if RESTRICTED.search(slug + " " + titles.get(slug, "")):
            continue
        hits = mentions(pattern, rec["text"])
        counts["topics"] += 1
        counts["earlier_hits"] += bool(old["mentions"])
        counts["hits"] += bool(hits)
        counts["newly_matched"] += bool(hits and not old["mentions"])
        counts["legacy_only"] += bool(old["mentions"] and not hits)
        counts["mentions"] += len(hits)
        output[url] = dict(contest=slug, rank=rank, url=url, title=titles.get(slug, slug),
                           kind="primary", methods=hits)
    return output


def directory(source, output, counts):
    import yaml

    if digest(source.read_bytes()) != SOURCE_SHA:
        raise ValueError("Unexpected upstream source revision")
    groups = yaml.safe_load(source.read_bytes())["competitions"]
    for row in groups:
        slug = row["link"].rstrip("/").split("/")[-1]
        if (not SLUG.fullmatch(slug) or RESTRICTED.search(slug + " " + row["title"])
                or str(row["done"]).lower() != "true"):
            continue
        for item in row["solutions"] or []:
            if not str(item["rank"]).isdigit() or not 1 <= int(item["rank"]) <= 10:
                continue
            source_url = urlsplit(item["link"])
            if source_url.netloc not in ("github.com", "www.kaggle.com") or source_url.query:
                continue
            path = source_url.path.rstrip("/")
            if source_url.netloc == "www.kaggle.com":
                if not path.startswith("/c/" + slug + "/"):
                    continue
                path = "/competitions/" + path[3:]
            url = "https://" + source_url.netloc + path
            if (not re.fullmatch(r"https://[\w./%+~-]+", url) or RESTRICTED.search(url)
                    or "/../" in url):
                continue
            rank = int(item["rank"])
            if url in output:
                prior = output[url]
                counts["overlap" if (rank, slug) == (prior["rank"], prior["contest"]) else "conflict"] += 1
                if prior["kind"] == "directory" and (rank, slug) != (prior["rank"], prior["contest"]):
                    prior["reject"] = True
                continue
            output[url] = dict(contest=slug, rank=rank, url=url, kind="directory",
                               title=row["title"], methods={}, format=item["kind"])


def verify_paths(folder):
    for slug, card in json.loads((ROOT / "paths.json").read_bytes()).items():
        lines = (folder / (slug + ".md")).read_text().splitlines()
        for row in card["teams"]:
            line = lines[row["line"]-1]
            if (row["team"] not in line or int(re.search("[0-9]+", line)[0]) != row["rank"]
                    or digest(line) != row["sha256"]):
                raise ValueError(f"Changed organizer summary for {slug}")


def build(openers, catalog, organizers, out):
    verify_paths(organizers)
    methods = (ROOT / "methods.tsv").read_text()
    rules = list(csv.DictReader(methods.splitlines(), delimiter="\t"))
    counts = Counter()
    rows = primary(openers, rules, counts)
    directory(catalog, rows, counts)
    keep = [r for r in rows.values() if not r.get("reject")]
    counts["directory"] = sum(r["kind"] == "directory" for r in keep)
    counts["kaggle_contests"] = len({r["contest"] for r in keep})
    counts["kaggle_slots"] = len({(r["contest"], r["rank"]) for r in keep})
    payload = compact(dict(version=1, rows=keep, methods=digest(methods), counts=dict(counts),
                           directory=DIRECTORY, paths=digest((ROOT / "paths.json").read_bytes())))
    # The canonical digest covers uncompressed JSON, independent of zlib version.
    out.write_bytes(gzip.compress(payload, mtime=0))
    print(digest(payload), dict(counts))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("openers", "catalog", "organizers", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    build(args.openers, args.catalog, args.organizers, args.output)
