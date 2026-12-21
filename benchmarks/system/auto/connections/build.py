"""Rebuild the public title terms and typed notebook links without running notebook code."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re

from ml_system.auto import frontier, seal
from ml_system.campaign import expanded, notebooks

HERE = Path(__file__).parent
ORIGIN = "https://papers.nips.cc/paper_files/paper/"
YEARS = range(2015, 2025)


def volume(year, raw):
    text = raw.decode("utf8")
    n = re.search(r'class="paper-count">(\d+) papers', text)
    entries = re.findall(
        rf'<a [^<>]*?href="/paper_files/paper/{year}/hash/([a-f0-9]{{32}}-Abstract[\w-]*\.html)"[^>]*>(.*?)</a>',
        text,
        re.S,
    )
    if not n or not entries or len(entries) != int(n[1]) or len(dict(entries)) != len(entries):
        raise ValueError(f"Incomplete or ambiguous title listing for {year}")
    return {f"{year}/hash/{key}": unescape(title).strip() for key, title in entries}


def titles(folder):
    sources, rows = {}, {}
    for year in YEARS:
        raw = (folder / f"{year}.html").read_bytes()
        records = volume(year, raw)
        rows.update({k: sorted(frontier.terms(v)) for k, v in records.items()})
        sources[str(year)] = dict(
            url=ORIGIN + str(year), papers=len(records), sha256=sha256(raw).hexdigest()
        )
    return dict(volumes=sources, records=rows)


def dependencies():
    catalog = expanded.Expanded()
    counts, examples = Counter(), {}
    triples, sites = Counter(), {}
    participants = 0
    kinds = Counter()
    active = 0
    calls = {}
    locations = {}

    def record(row, position):
        ref = locations.setdefault(
            row["id"],
            dict(url=row["url"], code_sha256=row["code_sha256"], format=row["format"], sites={}),
        )
        ref["sites"][str(position)] = row["steps"][position]

    for i, label in enumerate(catalog.atoms):
        rows = catalog.methods[i]
        example = catalog.get(catalog.rows[rows[0]][0])
        position = next(i for i, s in enumerate(example["steps"]) if s[0] == label)
        record(example, position)
        calls[label] = dict(programs=len(rows), example=example["id"], site=position)
    for key, _, edges, _, _ in catalog.rows:
        if not edges:
            continue
        row = catalog.get(key)
        if len(row["edges"]) != edges or not row["code_sha256"].startswith(key):
            raise ValueError("Mismatched notebook")
        here = {}
        for (u, r, v), (a, b) in notebooks.paths(row, 2):
            here.setdefault((u, r, v), (a, b))
        if here:
            active += 1
        for triple, (a, b) in here.items():
            counts[triple] += 1
            if triple not in examples:
                examples[triple] = [key, a, b]
                record(row, a)
                record(row, b)
            kinds[triple[1]] += 1
        # Both arcs must refer to the very same middle call in the same program.
        # A match between two aggregated pair labels would invent connections.
        chains = {}
        for route, positions in notebooks.paths(row, 3):
            chains.setdefault(route, positions)
        if chains:
            participants += 1
        for route, positions in chains.items():
            triples[route] += 1
            if route not in sites:
                sites[route] = [key, *positions]
                for pos in positions:
                    record(row, pos)
    return dict(
        corpus=catalog.report["combined"],
        participating=active,
        with_chains=participants,
        chains=[[*k, n, *sites[k]] for k, n in sorted(triples.items())],
        calls=calls,
        locations=locations,
        kinds=dict(kinds),
        links=[[*k, n, *examples[k]] for k, n in sorted(counts.items())],
    )


def pack(value):
    binary = json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    return gzip.compress(binary, mtime=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Local YEAR.html publisher listings for 2015–2024"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, value in [("titles", titles(args.folder)), ("paths", dependencies())]:
        path = args.out / (name + ".json.gz")
        with path.open("xb") as f:
            f.write(pack(value))
        print(name, seal.sha(path), len(value.get("links", value.get("records"))))


if __name__ == "__main__":
    main()
