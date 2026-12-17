"""Compile complementary community links and static notebook paths. Never import notebook code."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from benchmarks.campaign.solution_register import SOURCE_SHA, DIRECTORY, compact
from ml_system.campaign import code_flow, solutions
from ml_system.campaign.harvest import SLUG, RESTRICTED
from ml_system.campaign.techniques import LIMIT, provenance


def leads(raw, seen):
    import yaml

    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Directory revision mismatch")
    by_url = defaultdict(set)
    for row in yaml.safe_load(raw)["competitions"]:
        slug = row["link"].rstrip("/").split("/")[-1]
        if (not SLUG.fullmatch(slug) or RESTRICTED.search(slug + " " + row["title"])
                or str(row["done"]).lower() != "true"):
            continue
        for item in row["solutions"] or []:
            link = urlsplit(item["link"])
            if link.netloc not in {"github.com", "www.kaggle.com"} or link.query:
                continue
            path = link.path.rstrip("/")
            if link.netloc == "www.kaggle.com":
                if not path.startswith("/c/" + slug + "/"):
                    continue
                path = "/competitions/" + path[3:]
            url = "https://" + link.netloc + path
            if (not re.fullmatch(r"https://[\w./%+~-]+", url) or RESTRICTED.search(url)
                    or "/../" in url or url.lower() in seen):
                continue
            rank = int(item["rank"]) if str(item["rank"]).isdigit() else 0
            by_url[url].add((slug, rank, row["title"], item["kind"]))
    for url, values in sorted(by_url.items()):
        if len(values) == 1:
            slug, rank, title, fmt = values.pop()
            if 10 < rank <= 250:
                yield dict(contest=slug, title=title, url=url, rank=rank, kind="lead", format=fmt)


def notebooks(root, seen, counts):
    digests = set()
    for r in json.loads((root / "sources.json").read_bytes()):
        counts["input"] += 1
        url = provenance(r)
        if (r["source_type"] != "kaggle-notebook" or not SLUG.fullmatch(r["contest"])
                or RESTRICTED.search(url + " " + r["contest"])):
            counts["excluded"] += 1
            continue
        if url.lower() in seen or r["sha256"] in digests:
            counts["duplicate"] += 1
            continue
        path = root / "code-cache" / (r["sha256"] + Path(r["path"]).suffix)
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != r["sha256"] or len(raw) > LIMIT:
            raise ValueError("Change in pinned notebook")
        seen.add(url.lower())
        digests.add(r["sha256"])
        edges, errors = code_flow.extract(path, raw)
        counts["with_parse_errors"] += bool(errors)
        distinct = {}
        for rel, src, dst, start, end in edges:
            if src == dst or (rel, src, dst) in distinct:
                continue
            points = [json.loads(p) for p in (start, end)]
            distinct[rel, src, dst] = [rel, src, dst, *[[p["cell"], p["line"]] for p in points]]
        if distinct:
            counts["paths"] += len(distinct)
            yield dict(contest=r["contest"], url=url, kind="notebook", rank=None,
                       sha256=r["sha256"], version=r["notebook_version"], edges=list(distinct.values()))
        else:
            counts["no_path"] += 1


def build(directory, harvest):
    existing = solutions.catalog()[0]
    seen = {r["url"].lower() for r in existing}
    counts = Counter()
    links = list(leads(directory.read_bytes(), seen))
    seen.update(r["url"].lower() for r in links)
    code = list(notebooks(harvest, seen, counts))
    counts.update(links=len(links), notebooks=len(code))
    counts["contests_total"] = len({r["contest"] for r in existing + links + code})
    return dict(counts=dict(counts), register=solutions.REGISTER, directory=DIRECTORY,
                manifest=sha256((harvest / "sources.json").read_bytes()).hexdigest(), rows=links + code)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "harvest", "out"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    result = build(a.directory, a.harvest)
    raw = compact(result) + b"\n"
    with a.out.open("xb") as f:
        f.write(raw)
    print(result["counts"], sha256(raw).hexdigest())
