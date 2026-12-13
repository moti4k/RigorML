"""Merge audited supplements in memory. Keep the original C84 snapshot reproducible."""
from collections import Counter
import gzip
from hashlib import sha256
import json

from . import effects
from .notebooks import Catalog, scope

BUNDLE = "notebooks-c110.jsonl.gz"


class Expanded(Catalog):
    def __init__(self, root=effects.ROOT):
        super().__init__(root)
        self.extra = {}
        self.copies = {}
        pin = json.loads((root / "notebooks-c110.json").read_text())
        data = (root / BUNDLE).read_bytes()
        if sha256(data).hexdigest() != pin["sha256"]:
            raise ValueError("Changed notebook supplement")
        statuses = Counter()
        for line in gzip.decompress(data).splitlines():
            item = json.loads(line)
            status = item.pop("status")
            statuses[status] += 1
            if status in ("analyzed", "duplicate"):
                self.add(item, status == "duplicate")
        if dict(statuses) != pin["statuses"]:
            raise ValueError("Unreconciled supplement")
        authors = {(a, b) for r in self.rows for _, a, b in r[-1]}
        direct = {(a, b) for r in self.rows for v, a, b in r[-1] if v}
        self.report["supplement"] = pin
        self.report["combined"] = dict(programs=len(self.ids), contests=len(self.contests),
                                       calls=self.report["calls"], authors=len(authors), direct_authors=len(direct),
                                       competition_ranks=len({a for a, _ in authors if a}),
                                       notebook_ranks=len({b for _, b in authors if b}),
                                       graphs=sum(bool(row[2]) for row in self.rows),
                                       ranked_author=sum(bool(row[-1]) for row in self.rows),
                                       ranked_author_graph=sum(bool(row[-1]) and bool(row[2]) for row in self.rows),
                                       edges=sum(row[2] for row in self.rows))

    def add(self, item, duplicate):
        key = item["id"]
        src = {k: item.pop(k) for k in ("contests", "ranks", "sha256", "version", "kernel", "slot", "votes")}
        ranks = [True, src["ranks"].get("Competitions"), src["ranks"].get("Scripts")]
        if duplicate:
            i = self.ids[key]
            if self._get(i)["code_sha256"] != item["code_sha256"]:
                raise ValueError("Notebook id collision")
            self.copies.setdefault(i, []).append(src)
            _, methods, edges, contests, authors = self.rows[i]
            self.rows[i] = (key, methods, edges, sorted(set(contests + src["contests"])), [*authors, ranks])
        else:
            if key in self.ids or not item["code_sha256"].startswith(key):
                raise ValueError("Check normalized program ID")
            i = self.ids[key] = len(self.rows)
            for label in sorted({s[0] for s in item["steps"]} - set(self.labels)):
                self.labels[label] = len(self.atoms)
                self.atoms.append(label)
            methods = sorted({self.labels[s[0]] for s in item["steps"]})
            for m in methods:
                self.methods.setdefault(m, []).append(i)
            self.rows.append((key, methods, len(item["edges"]), src["contests"], [ranks]))
            self.extra[i] = dict(**item, canonical=src, matches=[], scopes=src["contests"])
            self.report["calls"] += len(item["steps"])
            self.report["edges"] += len(item["edges"])
        for slug in src["contests"]:
            self.contests.setdefault(scope(slug), set()).add(i)
            self.mentions.setdefault(scope(slug), set()).add(i)

    def _get(self, i):
        row = dict(self.extra[i]) if i in self.extra else super()._get(i)
        if i in self.copies:
            row["matches"] = [*row["matches"], *self.copies[i]]
            row["scopes"] = sorted(set(row["scopes"] + self.rows[i][3]))
        return row
