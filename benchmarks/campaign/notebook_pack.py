"""Bundle normalized code signatures and source anchors. No raw notebook text is stored."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

from ml_system.campaign import research_index
from .notebook_archive import REPO, REV
from .notebook_snapshot import rankings

BLOCK = 128
NAME = "notebooks-c84"
ARCHIVE = f"https://github.com/{REPO}/tree/{REV}/dataset"


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()


def rows(path):
    with gzip.open(path) as stream:
        for line in stream:
            yield json.loads(line)


def tracks(authors):
    return {k: len({rank for ranks in authors for track, rank in ranks if track == k})
            for k in ("Competitions", "Scripts")} | {"unique": len(authors)}


def project(meta):
    """Read only public handle and ID from the Users table. No identities in the bundle."""
    ranks = rankings(meta / "UserAchievements.csv")
    handles = {}
    with (meta / "Users.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Id"] in ranks:
                handles[row["UserName"].lower()] = ranks[row["Id"]]
    if len(handles) != len(ranks):
        raise ValueError("Check the two Meta Kaggle versions")
    return handles


def old_scope():
    result = defaultdict(set)
    with research_index.materialize(research_index.DEFAULT) as db, closing(research_index.connect(db)) as conn:
        for contest, url, key in conn.execute("select contest,url,digest from source_scope"):
            result[key].add(contest.lower())
            result[url.lower()].add(contest.lower())
    return result


def batches(direct, archive):
    # Keep the initial page order stable as additional sources arrive.
    yield direct, (r for r in rows(direct) if r.get("batch", 1) == 1)
    yield archive, rows(archive)
    yield direct, (r for r in rows(direct) if r.get("batch") == 2)


def source_digest(meta, name):
    """Streaming projections keep the digest of the complete public download."""
    receipt = meta / f"{name}.sha"
    if receipt.exists():
        digest = receipt.read_text().strip()
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"Bad digest for {name}")
        return digest
    with (meta / f"{name}.csv").open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pack(meta, out):
    out.mkdir(exist_ok=True, parents=True)
    direct = meta / (NAME + ".jsonl.gz")
    joined = meta / "rankjoin.json"
    handles = json.loads(joined.read_bytes()) if joined.exists() else project(meta)
    inventory = {tuple(sorted(v.items())) for v in handles.values()}
    if tracks(inventory) != {"Competitions": 250, "Scripts": 250, "unique": 478}:
        raise ValueError("Ranking snapshot mismatch")
    old = old_scope()
    authors, contests, summary = defaultdict(set), defaultdict(set), Counter()
    groups, metadata = {}, {}
    archive = meta / "full.jsonl.gz"
    methods, relationships = Counter(), Counter()
    receipts, direct_states = [], Counter()
    for path, entries in batches(direct, archive):
        for row in entries:
            live = path == direct
            if live:
                authors["eligible"].add(tuple(sorted(row["ranks"].items())))
                direct_states[row["status"]] += 1
                receipts.append({k: v for k, v in row.items() if k not in ("steps", "edges")})
            if row["status"] not in ("analyzed", "duplicate"):
                continue
            h = row["code_sha256"]
            names = [s.lower() for s in row["contests"]]
            ref = row.get("ref")
            if live:
                source = {"version": row["version"], "ranks": row["ranks"]}
                track = "direct"
            else:
                source = {"blob": row["blob"]}
                track = "archive_handle"
                if ref:
                    rank = handles.get(ref.partition("/")[0].lower())
                    if rank:
                        source["ranks"] = rank
            source["sha256"] = row["sha256"]
            source["contests"] = names
            if "ranks" in source:
                rank = tuple(sorted(source["ranks"].items()))
                authors[track].add(rank)
                authors["combined"].add(rank)
                summary[track + "_files"] += 1
            g = groups.setdefault(h, {"scopes": set(), "sources": [], "known": False})
            related = old.get(source["sha256"], set())
            if ref:
                related = related | old.get("https://www.kaggle.com/code/" + ref.lower(), set())
            g["known"] |= bool(related)
            g["scopes"].update(related)
            g["scopes"].update(names)
            if (not g["sources"] or "ranks" in source) and source not in g["sources"]:
                g["sources"].append(source)
            if row["status"] == "analyzed" and h not in metadata:
                metadata[h] = (len(row["steps"]), len(row["edges"]))
                methods.update(s[0] for s in row["steps"])
                relationships.update(edge[2] for edge in row["edges"])
    if groups.keys() != metadata.keys():
        raise ValueError("Orphaned duplicate")
    if len({h[:16] for h in metadata}) != len(metadata):
        raise ValueError("Ambiguous program IDs")
    index, cache, page, pages = [], set(), [], []
    atoms = sorted(methods)
    labels = {s: i for i, s in enumerate(atoms)}
    if not all(re.fullmatch(r"[a-z0-9-]+:[a-z0-9-]+", s) for s in atoms):
        raise ValueError("Unexpected method token")
    detail = out / (NAME + "-graphs.jsonl.gz")
    combo = set()
    with detail.open("wb") as stream:
        def flush():
            raw = gzip.compress(b"".join(page), compresslevel=6, mtime=0)
            pages.append([stream.tell(), len(raw), sha256(raw).hexdigest()])
            stream.write(raw)
            page.clear()

        for path, entries in batches(direct, archive):
            for row in entries:
                if row["status"] != "analyzed" or (h := row["code_sha256"]) in cache:
                    continue
                cache.add(h)
                key = h[:16]
                info = groups[h]
                steps, edges = row["steps"], row["edges"]
                signals = sorted({labels[v[0]] for v in steps})
                scopes = sorted(info["scopes"])
                sources = info["sources"]
                ranks = [[s.get("version", 0), s["ranks"].get("Competitions"), s["ranks"].get("Scripts")]
                         for s in sources if s.get("ranks")]
                # Only the canonical file supplies locators. A normalized copy can have different line numbers.
                item = dict(id=key, canonical=sources[0], matches=sources[1:], scopes=scopes,
                            format=row["format"], code_sha256=h, parsed=row["parsed"], units=row["units"],
                            trace_errors=row["trace_errors"], steps=steps, edges=edges)
                scope = set(s for src in sources for s in src["contests"])
                for label, active in (("programs", True), ("methods", steps), ("graphs", edges),
                                      ("cross_method", any(steps[a][0] != steps[b][0] for a, b, _ in edges)),
                                      ("prior_source_match", info["known"]), ("ranked_author", ranks),
                                      ("ranked_author_graph", ranks and edges), ("notebooks", row["format"] == "ipynb")):
                    if active:
                        summary[label] += 1
                        contests[label].update(scope)
                for a, b, rel in edges:
                    combo.add((steps[a][0], steps[b][0], rel))
                index.append([key, signals, len(edges), sorted(scope), scopes, ranks])
                page.append(encode(item) + b"\n")
                if len(page) == BLOCK:
                    flush()
        if page:
            flush()
    order = {p["version"]: i for i, p in enumerate(json.loads((meta / "selection.json").read_bytes()))}
    receipts.sort(key=lambda r: order[r["version"]])
    receipts_file = out / (NAME + "-selection.jsonl.gz")
    receipts_file.write_bytes(gzip.compress(b"".join(encode(r) + b"\n" for r in receipts), mtime=0))
    keyfile = out / (NAME + "-index.json.gz")
    keyfile.write_bytes(gzip.compress(encode(dict(atoms=atoms, pages=pages, block=BLOCK, rows=index)), mtime=0))
    files = {f.name: sha256(f.read_bytes()).hexdigest() for f in (detail, keyfile, receipts_file)}
    stats = dict(version=1, archive=ARCHIVE, archive_scan=json.loads(archive.with_suffix(".counts").read_bytes()),
                 meta_version=2428, sources={t: source_digest(meta, t) for t in
                 ("UserAchievements", "Users", "Kernels", "Competitions", "KernelVersionCompetitionSources")},
                 files=files, ranks=tracks(inventory), coverage={k: tracks(v) for k, v in authors.items()},
                 programs=dict(summary), contest_counts={k: len(v) for k, v in contests.items()},
                 direct_status=dict(direct_states), calls=sum(methods.values()), methods=len(atoms),
                 relations=dict(relationships), edges=sum(relationships.values()), distinct_relations=len(combo))
    print(json.dumps({k: stats[k] for k in ["coverage", "programs", "contest_counts", "edges", "methods"]}))
    (out / (NAME + ".json")).write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("meta", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    pack(args.meta, args.out)
