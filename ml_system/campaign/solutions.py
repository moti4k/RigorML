"""Find and contrast public competition approaches without treating rank as an ablation."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from math import log
from pathlib import Path
import re
from urllib.parse import urlsplit

from .effects import checked_effects

ROOT = Path(__file__).resolve().parents[2] / "benchmarks/campaign/solutions"
REGISTER = "82f7e709b02c5601132d04ac416c7ac7b5b33dff955365ebb959c0aca3c7da39"
HISTORICAL = "7e167ac29e205d2c017834b0aaf61bea11fc0e43a41f7f20e54c9f45577cb170"
SCOPE = {
    "organizer": "DrivenData organizer summary with a proposed local test.",
    "primary": "Kaggle final rank. A text match can describe a failed attempt or a citation.",
    "directory": "Community link only. Verify the placement and method before using it.",
}
NOISE = frozenset("a the an and with for of in to for by as on how or is model models data from ml using use "
                  "and competition challenge predict predicting solution approach training machine learning test "
                  "и для на по как в из по что с от при данных модель задачи прогноз".split())
ALIASES = {
    "изображ": "image vision", "сним": "image", "сегментац": "segmentation", "маск": "masks", "спутник": "satellite",
    "келп": "kelp", "водоросл": "kelp", "облак": "cloud", "облач": "cloud", "классиф": "classification",
    "прогнозир": "forecasting", "спрос": "demand", "электроэнерг": "energy", "ряд": "series",
    "документ": "document", "текст": "text", "регресс": "regression", "табли": "tabular",
    "поиск": "retrieval", "шторм": "storm", "датчик": "sensors", "калибров": "calibration",
    "дистилл": "distillation", "отбор": "selection", "ранжир": "ranking", "катбуст": "catboost",
    "ансамб": "blending", "порог": "threshold", "аугментац": "augmentation", "холодн": "cold",
    "аэропорт": "airport", "задерж": "delay", "спектр": "spectra", "бюджет": "budget",
}
SYNONYMS = {"electricity": "energy", "segmented": "segmentation", "forecast": "forecasting", "lgbm": "lightgbm",
            "xgb": "xgboost", "segmentation": "masks", "nlp": "text", "vision": "image",
            "images": "image", "lag": "lags", "ensemble": "blending", "chromatography": "spectra",
            "sensor": "sensors", "duplicates": "copies", "documents": "document", "logloss": "calibration"}


def terms(text):
    words = set(re.findall(r"[^\W_]+", text.casefold())) - NOISE
    for word in list(words):
        if word in SYNONYMS:
            words.add(SYNONYMS[word])
        if re.search("[а-я]", word):
            for prefix, expansions in ALIASES.items():
                if word.startswith(prefix):
                    words.update(expansions.split())
    return words


def canonical(value):
    value = value.strip().casefold().rstrip("/")
    if "://" in value:
        value = urlsplit(value).path.strip("/")
    parts = value.split("/")
    slug = parts[1] if len(parts) > 1 and parts[0] in {"c", "competitions", "drivendata", "drivendataorg"} else value
    if not re.fullmatch(r"[a-z0-9_-]+", slug):
        raise ValueError(f"Unknown competition format {value!r}")
    return slug


def read_catalog(root=ROOT, *, historical=False):
    """Use the archived index explicitly when replaying the earlier study."""
    filename = "register.json.gz" if historical else "register-2431.json.gz"
    raw = gzip.decompress((root / filename).read_bytes())
    if sha256(raw).hexdigest() != (HISTORICAL if historical else REGISTER):
        raise ValueError("Changed solution register")
    index = json.loads(raw)
    if not historical:
        manifest = json.loads((root / "meta-2431.json").read_bytes())
        if index["source"] != manifest or index["archive"] != HISTORICAL:
            raise ValueError("Changed source manifest")
    paths = (root / "paths.json").read_bytes()
    methods = (root / "methods.tsv").read_bytes()
    if sha256(paths).hexdigest() != index["paths"] or sha256(methods).hexdigest() != index["methods"]:
        raise ValueError("Changed solution metadata")
    rules = {r["method"]: r for r in csv.DictReader(methods.decode().splitlines(), delimiter="\t")}
    sources = json.loads(paths)
    effects = defaultdict(list)
    reports = checked_effects() if not historical else checked_effects(ROOT.parent / "effects-c84.json")
    postings = {(r["url"], r["rank"]): r.get("opener") for r in index["rows"] if r["kind"] == "primary"}
    for e in reports:
        if e.get("opener_sha256") and postings.get((e["url"], e["rank"])) != e["opener_sha256"]:
            raise ValueError("Reviewed comparison does not match the ranked post")
        effects[e["url"]].append({k: e[k] for k in ("change", "control", "outcomes", "lines")})
    rows = []
    for slug, record in sources.items():
        for team in record["teams"]:
            rows.append(dict(team, kind="organizer", contest=slug, tags=record["tags"],
                             title=record["title"], url=record["source"] + "#L" + str(team["line"])))
    rows.extend(index["rows"])
    counts = dict(index["counts"], organizer_paths=len(rows)-len(index["rows"]), organizer_contests=len(sources),
                  methods=len(rules), materials=len(rows))
    counts["contests"] = len({r["contest"] for r in rows})
    counts["slots"] = len({(r["contest"], r["rank"]) for r in rows})
    seen = set()
    for r in rows:
        u = urlsplit(r["url"])
        if (u.scheme != "https" or u.netloc not in {"github.com", "www.kaggle.com"} or r["url"] in seen
                or not 1 <= r["rank"] <= 10 or r["kind"] not in SCOPE or set(r["methods"])-rules.keys()):
            raise ValueError("Invalid source or method")
        seen.add(r["url"])
        if r["url"] in effects:
            r["comparisons"] = effects[r["url"]]
        r["_terms"] = terms(" ".join([r["contest"], r["title"], r.get("tags", ""), *r.get("path", ())]))
    counts["reported_comparisons"] = sum(len(r.get("comparisons", ())) for r in rows)
    return rows, rules, counts


catalog = lru_cache(maxsize=2)(read_catalog)


def search(text="", *, contest=None, exclude=(), kind=None, stage=None, method=None, limit=6):
    rows, rules, _ = catalog()
    if limit < 1 or (method and method not in rules) or (stage and stage not in {r["stage"] for r in rules.values()}):
        raise ValueError("Use a positive limit and a known method or stage")
    target = canonical(contest) if contest else None
    blocked = {canonical(name) for name in exclude}
    query = terms(text)
    if text.strip() and not query:
        return []
    named = {k for k, rule in rules.items() if re.search(r"(?<!\w)(?:" + rule["pattern"] + r")(?!\w)", text, re.I)
             or k in query or k.replace("-", " ") in text.casefold()}
    if method:
        named.add(method)
    eligible = [r for r in rows if r["contest"].lower() not in blocked and
                (not target or r["contest"].lower() == target) and (not kind or r["kind"] == kind)]
    freq = Counter(w for r in eligible for w in query & r["_terms"])
    ranked = []
    for r in eligible:
        matched = sorted(k for k in r["methods"] if not stage or rules[k]["stage"] == stage)
        if (method and method not in matched) or (stage and not matched):
            continue
        overlap = r["_terms"] & query
        hits = named.intersection(matched)
        if query and not (overlap or hits):
            continue
        points = sum(1 + log((1+len(eligible))/(1+freq[w])) for w in sorted(overlap)) + 6*len(hits)
        ranked.append((-points, list(SCOPE).index(r["kind"]), r["rank"], r["contest"], r["url"],
                       r, sorted(hits or matched)))
    result, other, used = [], [], set()
    for *_, row, keys in sorted(ranked):
        item = {k: v for k, v in row.items() if k not in {"_terms", "tags", "methods"}}
        item["methods"] = list(row["methods"])
        item["scope"] = SCOPE[row["kind"]]
        if row["kind"] == "primary":
            item["mentions"] = {k: dict(line=n, sha256=h, caution=c) for k, (n, h, c) in row["methods"].items()}
            if keys:
                focus = sorted(keys, key=lambda k: (row["methods"][k][2], row["methods"][k][0], k))[0]
                item.update(focus=focus, test=rules[focus]["test"])
        (other if row["contest"] in used and not target else result).append(item)
        used.add(row["contest"])
        if len(result) >= limit:
            break
    return (result + other)[:limit]


def related(text, limit=2):
    """Use only the reviewed paths in automatic briefs. Prevent one generic word from routing the task."""
    q = terms(text)
    if not q:
        return []
    rows = search(text, kind="organizer", limit=12)
    by_url = {r["url"]: r for r in catalog()[0] if r["kind"] == "organizer"}
    weak = {"text", "image", "vision", "classification", "series", "time", "tabular", "regression", "nlp",
            "forecasting", "document", "masks", "segmentation", "features", "ensemble", "blending"}
    return [r for r in rows if len(q & by_url[r["url"]]["_terms"]) >= 2
            and (q & by_url[r["url"]]["_terms"])-weak][:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--contest")
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--kind", choices=list(SCOPE))
    parser.add_argument("--stage")
    parser.add_argument("--method")
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--html", type=Path, help="Export all matching entries for offline exploration")
    args = parser.parse_args()
    try:
        _, rules, counts = catalog()
        if args.verify:
            print(json.dumps(dict(**counts, register=REGISTER), indent=2))
            return
        results = search(args.query, contest=args.contest, exclude=args.exclude, kind=args.kind, stage=args.stage,
                         method=args.method, limit=counts["materials"] if args.html else args.limit)
        if args.html:
            template = (ROOT / "explorer.html").read_text()
            data = json.dumps(dict(rows=results, methods=rules),
                              ensure_ascii=False).replace("<", r"\u003c")
            with args.html.open("x", encoding="utf-8") as f:
                f.write(template.replace("__DATA__", data))
            print(f"Wrote {len(results)} records to {args.html}")
        elif args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2))
        elif not results:
            print("No matching solutions.")
        else:
            for r in results:
                print(f"\n{r['title']} · #{r['rank']} · {r['contest']}")
                print(r["scope"])
                if r.get("path"):
                    print(" → ".join(r["path"]))
                elif r.get("focus"):
                    context = r["mentions"][r["focus"]]
                    print(f"{r['focus']} · line {context['line']}" + (" · review caution" if context["caution"] else ""))
                if r.get("test"):
                    print("Try · " + r["test"])
                print(r["url"])
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
