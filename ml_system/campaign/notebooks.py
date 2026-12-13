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

    def _cohort(self, domain, contest, exclude, track, max_rank, direct):
        if track not in (*TRACKS, None) or not 1 <= max_rank <= 250:
            raise ValueError("Check author track and rank cutoff")
        hidden = self._hidden(exclude)
        selected = self.contests.get(scope(contest), ()) if contest else None
        ranked = bool(track or direct or max_rank < 250)

        def eligible(row):
            return bool((not direct or row[0]) and any(
                n and n <= max_rank for n in (row[1:] if not track else [row[TRACKS.index(track) + 1]])))

        for i in domain:
            if i in hidden or (selected is not None and i not in selected):
                continue
            matches = any(eligible(r) for r in self.rows[i][-1])
            if ranked and not matches:
                continue
            if ranked and contest:
                # A normalized copy from a different competition cannot establish authorship here.
                record = self._get(i)
                sources = (record["canonical"], *record["matches"])
                if not any(scope(contest) in map(scope, s["contests"]) and
                           eligible([s.get("version"), s["ranks"].get("Competitions"), s["ranks"].get("Scripts")])
                           for s in sources if s.get("ranks")):
                    continue
            yield i, matches

    def patterns(self, *, method=None, length=2, contest=None, track=None, limit=5, exclude=(),
                 max_rank=250, direct=False):
        """One vote per program per distinct typed path. Include programs with zero paths."""
        if length not in (2, 3) or limit < 1:
            raise ValueError("Use a positive limit and two or three sites")
        if method and method not in self.labels:
            raise ValueError("Unknown method. See --methods for labels.")
        domain = self.methods[self.labels[method]] if method else range(len(self.rows))
        support = Counter()
        examples = {}
        total = covered = 0
        for i, _ in self._cohort(domain, contest, exclude, track, max_rank, direct):
            total += 1
            if not self.rows[i][2]:
                continue
            record = self._get(i)
            seen = set()
            for signature, nodes in paths(record, length, method):
                if signature in seen:
                    continue
                seen.add(signature)
                support[signature] += 1
                refs = examples.setdefault(signature, [])
                if len(refs) < 2:
                    refs.append(dict(id=record["id"], nodes=nodes))
            covered += bool(seen)
        order = sorted(support, key=lambda x: (-support[x], x))
        return dict(programs=total, with_matching_path=covered, distinct_paths=len(order),
                    unit="A normalized program contributes at most once to each directed path.",
                    patterns=[dict(path=list(key), programs=support[key], examples=examples[key])
                              for key in order[:limit]])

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
        pool = []
        for i, eligible in self._cohort(domain, contest, exclude, track, max_rank, direct):
            key, methods, edges, _, _ = self.rows[i]
            if not methods or (edges_only and not edges):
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
        # A long notebook can have many unrelated edges. Prefer a local
        # connection to the requested method within a diverse shortlist.
        if limit < 1:
            raise ValueError("Use a positive example limit")
        records = self.search(method=method, limit=max(24, limit), exclude=exclude)
        for ref in records:
            row = self.get(ref["id"], exclude)
            ref["connected"] = []
            seen = set()
            for route, nodes in paths(row, 2, method):
                if route not in seen:
                    ref["connected"].append(dict(path=list(route), nodes=nodes))
                    seen.add(route)
                if len(seen) == 3:
                    break
        return sorted(records, key=lambda row: not row["connected"])[:limit]


def paths(row, length, method=None):
    """Join by site index. Two calls with the same label are not the same site."""
    steps = row["steps"]
    onward = {}
    if length == 3:
        for i, j, relation in row["edges"]:
            onward.setdefault(i, []).append((j, relation))
    for i, j, relation in row["edges"]:
        a, b = steps[i][0], steps[j][0]
        if a == b:
            continue
        if length == 2:
            if not method or method in (a, b):
                yield (a, relation, b), [i, j]
            continue
        for k, other in onward.get(j, ()):
            c = steps[k][0]
            if i != k and b != c and (not method or method in (a, b, c)):
                yield (a, relation, b, other, c), [i, j, k]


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
    cli.add_argument("--length", type=int, choices=(2, 3), help="Sites per path for --patterns")
    actions = cli.add_mutually_exclusive_group()
    actions.add_argument("--stats", action="store_true")
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--patterns", action="store_true")
    actions.add_argument("--show")
    actions.add_argument("--compare", nargs=2)
    actions.add_argument("--diagram")
    actions.add_argument("--methods", action="store_true")
    args = cli.parse_args()
    try:
        if args.length and not args.patterns:
            raise ValueError("Use --length with --patterns")
        if args.patterns and (args.query or args.edges_only):
            raise ValueError("Use --method for path filtering. Programs without edges stay in the denominator.")
        from .expanded import Expanded
        db = Expanded()
        if args.stats:
            result = dict(combined=db.report["combined"], supplement=db.report["supplement"], original=summary())
        else:
            if args.verify:
                result = db.verify()
            elif args.patterns:
                result = db.patterns(method=args.method, length=args.length or 2, contest=args.contest,
                                     track=args.track, direct=args.direct, max_rank=args.max_rank,
                                     exclude=args.exclude, limit=args.limit)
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
