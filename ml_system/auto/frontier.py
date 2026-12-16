"""Explore publisher metadata, adjacent concepts and measured trials without merging their evidence."""

from collections import Counter, defaultdict
from hashlib import sha256
from html import unescape
import json
import math
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen
from . import seal

HERE = Path(__file__).parent
INDEX = HERE / "proceedings.json"
SUPPLEMENT = HERE / "proceedings_extra.json"
BASE = "https://proceedings.mlr.press/"
MAX_BYTES = 16_000_000
STOP = set(
    "a an and any are as at by can do does for from has how if in into is it its of on or our out that the their this to under up via was we what when where which who why with without you your towards using through new based one more than learning models model data approach methods algorithm algorithms study machine deep".split()
)
# Additional bilingual anchors only. Original terms are kept, and never sent to the network.
ALIASES = {
    "прогноз": "forecasting prediction",
    "временн": "temporal time series",
    "сдвиг": "shift distribution",
    "калибр": "calibration",
    "ошиб": "error residual",
    "остац": "residual",
    "остат": "residual",
    "признак": "feature",
    "таблич": "tabular",
    "взаимодейств": "interaction",
    "дисбаланс": "imbalance",
    "шум": "noise noisy",
    "неопредел": "uncertainty",
    "изображ": "image",
    "ранжир": "ranking",
    "стакан": "order book",
    "ликвид": "liquidity",
    "кауз": "causal",
    "граф": "graph",
    "поиск": "search retrieval",
    "пропуск": "missing",
    "текст": "text language",
    "размерност": "dimension reduction",
    "ядр": "kernel",
    "регрес": "regression",
    "классиф": "classification",
    "ансамбл": "ensemble",
    "матриц": "matrix",
    "рекоменд": "recommendation",
    "устойчив": "robust",
}


def terms(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return {w for w in re.findall(r"[^\W_]+", text) if 1 < len(w) <= 70 and not w.isdigit()} - STOP


def volume(number, raw):
    if not re.fullmatch(r"[1-9][0-9]{0,4}", str(number)) or len(raw) > MAX_BYTES:
        raise ValueError("Invalid PMLR volume or oversized response")
    prefix = f"v{number}/"
    rows = {}
    blocks = raw.decode("utf8").split('<div class="paper">')[1:]
    for block in blocks:
        part = block.split("</div>", 1)[0]
        m = re.search(r'<p class="title">([^<]+)</p>', part)
        k = re.search(
            'href="' + re.escape(BASE + prefix) + r'([a-zA-Z0-9_-]+)\.html">abs</a>',
            part,
        )
        if not m or not k:
            raise ValueError("Unrecognized publisher listing")
        title = unescape(m[1])
        if "preface" in title.casefold():
            continue
        key = prefix + k[1]
        if key in rows:
            raise ValueError("Repeated publisher id")
        rows[key] = sorted(terms(title))
    if not rows:
        raise ValueError("No paper records")
    return dict(raw=sha256(raw).hexdigest(), listed=len(blocks), indexed=len(rows), records=rows)


def build(files):
    out = {"volumes": {}, "records": {}}
    for path in sorted(files):
        number = int(path.stem[1:])
        v = volume(number, path.read_bytes())
        out["records"].update(v.pop("records"))
        out["volumes"][str(number)] = v
    return (
        json.dumps(out, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def expanded(text):
    q = terms(text)
    for k, extra in ALIASES.items():
        if any(w.startswith(k) for w in q):
            q.update(terms(extra))
    return q


def local_trials(text, root=HERE.parents[1]):
    """Show counterexamples with a checked file identity. Never change selection by metadata."""
    rows = json.loads((HERE / "trial_notes.json").read_bytes())
    found = []
    for row in rows:
        hit = sorted(expanded(text).intersection(terms(row["signals"])))
        if not hit:
            continue
        path = root / row["report"]
        if not path.is_file() or seal.sha(path) != row["sha256"]:
            found.append(dict(report=row["report"], via=hit, status="missing_or_changed"))
        else:
            found.append(dict(**row, via=hit, status="local_measurement"))
    return sorted(found, key=lambda r: (r["status"], -len(r["via"]), r["report"]))


class Frontier:
    def __init__(self, records):
        self.rows = {k: frozenset(v) for k, v in records.items()}
        postings = defaultdict(list)
        for k, row in self.rows.items():
            for term in row:
                postings[term].append(k)
        self.postings = dict(postings)
        self.idf = {
            t: math.log1p((len(records) - len(keys) + 0.5) / (len(keys) + 0.5))
            for t, keys in postings.items()
        }
        self.common = sorted(postings, key=lambda t: (-len(postings[t]), t))

    def rank(self, query, hide=None, omit=()):
        score = Counter()
        for term in sorted(query):
            for key in self.postings.get(term, ()):
                score[key] += self.idf[term]
        exclude = set(omit)
        scores = {
            k: v / (0.5 + len(self.rows[k]) / 14)
            for k, v in score.items()
            if k not in exclude and self.rows[k] != hide
        }
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))

    def suggest(self, ranked, query, n=12):
        sums = Counter()
        for k, w in ranked[:n]:
            for t in self.rows[k] - query:
                if len(self.postings[t]) >= 5:
                    sums[t] += w * self.idf[t]
        return sorted(sums, key=lambda t: (-sums[t], t))

    def explore(self, text, limit=6, pivots=()):
        if limit < 1:
            raise ValueError("Supply a positive display size")
        q = expanded(text)
        for key in pivots:
            if key not in self.rows:
                raise ValueError("Unknown publisher id")
            q.update(self.rows[key])
        ranked = self.rank(q, omit=pivots)
        extra = self.suggest(ranked, q)[:10]
        # Crossing one additional edge cannot remove a direct result.
        bridges = set(extra)
        second = self.rank(bridges, omit=pivots)

        def record(key, matched):
            return dict(
                ref=key,
                url=BASE + key + ".html",
                via=sorted(self.rows[key] & matched),
                terms=sorted(self.rows[key]),
                status="unreviewed",
            )

        return dict(
            coverage=len(self.rows),
            matched=len(ranked),
            direct=[record(k, q) for k, _ in ranked[:limit]],
            suggested_terms=extra,
            adjacent=[record(k, bridges) for k, _ in second if not self.rows[k] & q][:limit],
        )


def fuse(*rankings):
    """Equal reciprocal ranks. A repeated entry within one list gets one vote."""
    totals = Counter()
    for ranking in rankings:
        for i, t in enumerate(dict.fromkeys(ranking), 1):
            totals[t] += 1 / (10 + i)
    return sorted(totals, key=lambda t: (-totals[t], t))


def combined(base, more):
    if set(base["volumes"]) & set(more["volumes"]) or set(base["records"]) & set(more["records"]):
        raise ValueError("Overlapping publisher snapshots")
    counts = Counter()
    for key in more["records"]:
        m = re.fullmatch(r"v([1-9][0-9]{0,4})/[a-zA-Z0-9_-]+", key)
        if not m:
            raise ValueError("Bad publisher key")
        counts[m[1]] += 1
    if dict(counts) != {k: v["indexed"] for k, v in more["volumes"].items()}:
        raise ValueError("Incomplete supplement")
    return {k: {**base[k], **more[k]} for k in ("records", "volumes")}


def explore(text, limit=6, pivots=(), add=(), *, wide=False):
    doc = json.loads(INDEX.read_bytes())
    base = doc
    if wide:
        more = json.loads(SUPPLEMENT.read_bytes())
        doc = combined(base, more)
    for number in dict.fromkeys(add):
        if not re.fullmatch(r"[1-9][0-9]{0,4}", str(number)):
            raise ValueError("Require a numeric publisher volume")
        with urlopen(f"{BASE}v{number}/", timeout=20) as r:
            v = volume(number, r.read(MAX_BYTES + 1))
        if str(number) in doc["volumes"] and v["raw"] != doc["volumes"][str(number)]["raw"]:
            raise ValueError("Publisher revision changed, compare snapshots before replacing it")
        doc["records"].update(v.pop("records"))
        doc["volumes"][str(number)] = v
    wider = Frontier(doc["records"])
    result = dict(
        index=seal.sha(INDEX),
        added={str(n): doc["volumes"][str(n)] for n in add},
        **wider.explore(text, limit, pivots),
    )

    if wide:
        query = expanded(text)
        for key in pivots:
            query.update(doc["records"][key])
        old = Frontier(base["records"])
        original = old.suggest(old.rank(query, omit=pivots), query)
        # Reuse the full lists for fusion even if a term lies below the first ten.
        widened = wider.suggest(wider.rank(query, omit=pivots), query)
        result["supplement"] = seal.sha(SUPPLEMENT)
        result["core_suggestions"] = original[:10]
        result["combined_suggestions"] = fuse(original, widened)[:10]
    return result


def bind(cmds):
    p = cmds.add_parser(
        "frontier",
        help="Find papers and alternative queries by walking the local title index",
    )
    p.add_argument("query")
    p.add_argument(
        "--history",
        action="store_true",
        help="Include prior benchmark results. Omit for independent attempts.",
    )
    p.add_argument(
        "--wide",
        action="store_true",
        help="Include additional PMLR volumes and compare related terms against the core index",
    )
    p.add_argument("--pivot", action="append", default=[])
    p.add_argument("--limit", type=int, default=6)
    p.add_argument(
        "--add-volume",
        type=int,
        action="append",
        default=[],
        help="Fetch a public PMLR listing for this run. No query leaves this host.",
    )
    p.add_argument(
        "--public-topic",
        action="append",
        help="Explicit public terms to send to GitHub and Crossref",
    )


def main(a):
    result = explore(a.query, a.limit, a.pivot, a.add_volume, wide=a.wide)
    if a.history:
        result["previous_trials"] = local_trials(a.query)
    if a.public_topic:
        from .inquiry import lookup

        result["open"] = {
            topic: lookup(topic, limit=min(a.limit, 20)) for topic in dict.fromkeys(a.public_topic)
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))
