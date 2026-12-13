"""Search source-linked notebook plans, compare steps, or draw traced dependencies."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import math
import re

from . import effects

NAME = "notebooks-c84"
REPO = "sajedjalil/Data-Science-Pipeline-Detector"
TRACKS = ("competitions", "notebooks")
POLICY = ("Static code. A rank refers to the author. A call or an edge says nothing about "
          "leaderboard placement, executed paths or the sign of a score change.")


def link(source):
    if "version" in source:
        return f"https://www.kaggle.com/kernels/scriptcontent/{int(source['version'])}/download"
    return f"https://api.github.com/repos/{REPO}/git/blobs/{source['blob']}"


def scope(term):
    return re.sub(r"[-_\s]+", "-", term.casefold().strip())


def summary(root=effects.ROOT):
    return json.loads((root / (NAME + ".json")).read_bytes())


class Catalog:
    """Load the small posting list once and read only matching compressed pages."""
    def __init__(self, root=effects.ROOT):
        self.root = Path(root)
        self.report = summary(self.root)
        index = self.root / (NAME + "-index.json.gz")
        data = index.read_bytes()
        if sha256(data).hexdigest() != self.report["files"][index.name]:
            raise ValueError("Changed notebook index")
        parsed = json.loads(gzip.decompress(data))
        self.atoms = parsed["atoms"]
        self.pages = parsed["pages"]
        self.block = parsed["block"]
        self.path = self.root / (NAME + "-graphs.jsonl.gz")
        self.ids, self.methods, self.contests, self.mentions = {}, {}, {}, {}
        self.rows = []
        self.labels = {k: i for i, k in enumerate(self.atoms)}
        for i, (key, methods, edges, contests, scopes, ranks) in enumerate(parsed["rows"]):
            self.ids[key] = i
            for m in methods:
                self.methods.setdefault(m, []).append(i)
            for slug in contests:
                self.contests.setdefault(scope(slug), set()).add(i)
            for slug in scopes:
                self.mentions.setdefault(scope(slug), set()).add(i)
            self.rows.append((key, methods, edges, contests, ranks))
        if len(self.ids) != self.report["programs"]["programs"]:
            raise ValueError("Incomplete notebook index")
        self.last_block = (-1, None)

    def verify(self):
        for name, digest in self.report["files"].items():
            if sha256((self.root / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed file {name}")
        counts = Counter()
        for i, (key, methods, edges, _, _) in enumerate(self.rows):
            row = self._get(i)
            steps = row["steps"]
            if (row["id"] != key or not row["code_sha256"].startswith(key)
                    or sorted({self.labels[x[0]] for x in steps}) != methods or len(row["edges"]) != edges):
                raise ValueError(f"Invalid record {key}")
            if len(row["edges"]) != len(set(map(tuple, row["edges"]))) or any(
                    a == b or not (0 <= a < len(steps) and 0 <= b < len(steps)) for a, b, _ in row["edges"]):
                raise ValueError(f"Invalid endpoint {key}")
            counts.update({"programs": 1, "calls": len(steps), "edges": edges})
        if any(counts[k] != self.report[k] for k in ("edges", "calls")):
            raise ValueError("Wrong method or edge counts")
        return dict(counts)

    def _get(self, i):
        page, n = divmod(i, self.block)
        if self.last_block[0] != page:
            pos, size, expected = self.pages[page]
            with self.path.open("rb") as f:
                f.seek(pos)
                raw = f.read(size)
            if sha256(raw).hexdigest() != expected:
                raise ValueError(f"Corrupt notebook page {page}")
            self.last_block = page, gzip.decompress(raw).splitlines()
        return json.loads(self.last_block[1][n])

    def _hidden(self, exclude):
        return set().union(*(self.mentions.get(scope(c), set()) for c in exclude))

    def get(self, key, exclude=()):
        pos = self.ids.get(key)
        if pos is None or pos in self._hidden(exclude):
            raise ValueError("Unknown or excluded notebook ID")
        row = self._get(pos)
        row["url"] = link(row["canonical"])
        return row

    def search(self, text="", *, method=None, contest=None, track=None, limit=5, exclude=(),
               max_rank=250, direct=False, edges_only=False, diversify=True):
        if limit < 1 or track not in (*TRACKS, None) or not 1 <= max_rank <= 250:
            raise ValueError("Use a positive limit and an author cutoff between 1 and 250")
        if method and method not in self.labels:
            return []
        query = effects.tokens(text)
        if text and not query:
            return []
        matches = {}
        for m, label in enumerate(self.atoms):
            words = effects.tokens(label)
            if query & words:
                weight = math.log(1 + len(self.rows) / len(self.methods[m]))
                matches[m] = len(query & words) * weight / len(words) ** .5
        if method:
            domain = self.methods[self.labels[method]]
        elif contest:
            domain = self.contests.get(scope(contest), ())
        elif query:
            domain = set().union(*(self.methods[m] for m in matches))
        else:
            domain = range(len(self.rows))
        hidden = self._hidden(exclude)
        pool = []
        for i in domain:
            key, methods, edges, contests, ranks = self.rows[i]
            if (i in hidden or not methods or (edges_only and not edges)
                    or (contest and i not in self.contests.get(scope(contest), ()))):
                continue
            eligible = [r for r in ranks if (not direct or r[0])
                        and any(rank and rank <= max_rank for rank in
                                (r[1:] if not track else [r[TRACKS.index(track) + 1]]))]
            if (track or direct or max_rank < 250) and not eligible:
                continue
            score = sum(matches[m] for m in methods if m in matches)
            if query and not score:
                continue
            pool.append((-score, not bool(edges), not bool(eligible), -min(edges, 20), key, i))
        picked, extra, seen = [], [], set()
        for *_, i in sorted(pool):
            _, _, _, contests, _ = self.rows[i]
            if diversify and not seen.isdisjoint(contests):
                extra.append(i)
                continue
            picked.append(i)
            seen.update(contests)
            if len(picked) >= limit:
                break
        result = []
        for i in (picked + extra)[:limit]:
            item = self._get(i)
            src = item["canonical"]
            result.append(dict(id=item["id"], contests=src["contests"], url=link(src),
                               author_matches=[{"track_ranks": s["ranks"], "url": link(s),
                                                "linkage": "author-id" if s.get("version") else "archive-handle"}
                                               for s in [src, *item["matches"]] if s.get("ranks")],
                               methods=[self.atoms[m] for m in self.rows[i][1]], edges=len(item["edges"]),
                               sites=[s for s in item["steps"] if (s[0] == method if method else
                                      not query or self.labels[s[0]] in matches)][:4]))
        return result

    def examples(self, method, *, exclude=(), limit=2):
        return self.search(method=method, limit=limit, exclude=exclude)


def compare(a, b):
    def signatures(row):
        m = [s[0] for s in row["steps"]]
        return set(m), {(m[u], r, m[v]) for u, v, r in row["edges"]}

    def delta(x, y):
        return dict(shared=sorted(x & y), only_first=sorted(x - y), only_second=sorted(y - x))
    s1, e1 = signatures(a)
    s2, e2 = signatures(b)
    return dict(first=a["id"], second=b["id"], methods=delta(s1, s2), dependencies=delta(e1, e2),
                effect="unknown without matched runs")


def diagram(row):
    """Mermaid contains only curated labels and numeric positions, never raw code."""
    lines = ["flowchart TD"]
    for i, (method, cell, line, strength, column, _, _) in enumerate(row["steps"]):
        lines.append(f'  n{i}["{method} · {cell or "script"}/{line}+{column} · {strength}"]')
    for u, v, rel in row["edges"]:
        lines.append(f"  n{u} -->|{rel}| n{v}")
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("query", nargs="?", default="")
    cli.add_argument("--method")
    cli.add_argument("--contest")
    cli.add_argument("--track", choices=TRACKS)
    cli.add_argument("--direct", action="store_true", help="Require a direct author ID link")
    cli.add_argument("--max-rank", type=int, default=250)
    cli.add_argument("--edges-only", action="store_true")
    cli.add_argument("--exclude", action="append", default=[])
    cli.add_argument("--limit", type=int, default=5)
    actions = cli.add_mutually_exclusive_group()
    actions.add_argument("--stats", action="store_true")
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--show")
    actions.add_argument("--compare", nargs=2)
    actions.add_argument("--diagram")
    actions.add_argument("--methods", action="store_true")
    args = cli.parse_args()
    try:
        if args.stats:
            result = summary()
        else:
            db = Catalog()
            if args.verify:
                result = db.verify()
            elif args.show:
                result = db.get(args.show, args.exclude)
            elif args.methods:
                result = db.atoms
            elif args.compare:
                result = compare(*(db.get(k, args.exclude) for k in args.compare))
            elif args.diagram:
                print(diagram(db.get(args.diagram, args.exclude)))
                return
            else:
                result = db.search(args.query, method=args.method, limit=args.limit, track=args.track,
                                   contest=args.contest, exclude=args.exclude, max_rank=args.max_rank,
                                   direct=args.direct, edges_only=args.edges_only)
        print(json.dumps({"scope": POLICY, "result": result}, indent=2))
    except (ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
