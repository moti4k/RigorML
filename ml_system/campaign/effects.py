"""Look up first-person comparisons by method and evaluation panel."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2] / "benchmarks" / "campaign"
EFFECTS = ROOT / "effects-c84.json"
RECENT = ROOT / "solutions" / "contrasts-2431.json"
DIRECTIONS = ("better", "worse", "no reported gain", "unclear")
PANELS = ("cv", "public", "private", "lb", "reported")
ALIASES = {
    "lgbm": "lightgbm", "дарт": "dart",
    "стекинг": "stacking", "стэкинг": "stacking", "isotonic": "isotonic-regression",
    "аугментации": "augmentation", "сглаживание": "smoothing",
    "смешивание": "stacking", "свёртка": "convolution", "блендинг": "stacking",
    "волатильность": "volatility", "сжатие": "svd", "дистилляция": "distillation",
    "pca": "principal-components", "te": "target-encoding",
    "cv": "validation", "волатильности": "volatility",
}
NOISE = frozenset("a the an of in on for and from using how which when ml by this is for to as at vs "
                  "по что для в на и как с или за это из модели лучше ли".split())


def tokens(text):
    words = set(re.findall(r"[^\W_]+", text.casefold())) - NOISE
    for term in words.copy():
        if term in ALIASES:
            words.update(ALIASES[term].split("-"))
    return words


def checked_effects(path=None):
    data = json.loads((path or EFFECTS).read_bytes())
    if path is None:
        data.extend(json.loads(RECENT.read_bytes()))
    for item in data:
        if (not 1 <= item["rank"] <= 10 or not item["outcomes"]
                or set(item["outcomes"]) - set(PANELS)
                or set(item["outcomes"].values()) - set(DIRECTIONS)
                or not re.fullmatch(r"[a-f0-9]{64}", item["span_sha256"])
                or not item["lines"][1] >= item["lines"][0] > 0
                or not re.fullmatch(r"https://www.kaggle.com/competitions/[\w-]+/discussion/\d+", item["url"])
                or item["url"].split("/")[4] != item["contest"]):
            raise ValueError("Invalid reported comparison")
    return data


def search(text="", *, exclude=(), contest=None, panel=None, direction=None, limit=8):
    """Match method, change, control or task. Never infer effects from source popularity."""
    query = tokens(text)
    if limit < 1 or (text and not query):
        raise ValueError("Supply informative terms and a positive limit")
    def slug(value):
        return re.sub(r"[-_\s]+", "-", value.casefold().strip())
    hidden = {slug(v) for v in exclude}
    matches = []
    for row in checked_effects():
        if slug(row["contest"]) in hidden or (contest and slug(contest) != slug(row["contest"])):
            continue
        signs = row["outcomes"]
        if panel and panel not in signs:
            continue
        if direction and direction not in ([signs[panel]] if panel else signs.values()):
            continue
        keys = tokens(row["method"])
        terms = tokens(" ".join(row[k] for k in ("contest", "control", "change"))) | keys
        overlap = query & terms
        if query and not overlap:
            continue
        exact = text.casefold().strip().replace(" ", "-") in row["method"].casefold()
        score = 4 * bool(text and exact) + 2 * len(query & keys) + len(overlap)
        matches.append((score, row))
    # Surface counterexamples before additional support for the same top result.
    matches.sort(key=lambda pair: -pair[0])
    if matches and query:
        method = matches[0][1]["method"]
        first = set(matches[0][1]["outcomes"].values())
        for i, (_, item) in enumerate(matches[1:], 1):
            if item["method"] == method and set(item["outcomes"].values()) - first:
                matches.insert(1, matches.pop(i))
                break
    return [row for _, row in matches[:limit]]


def summary():
    rows = checked_effects()
    return dict(comparisons=len(rows), reports=len({r["url"] for r in rows}),
                competitions=len({r["contest"] for r in rows}),
                panels=dict(Counter(v for r in rows for v in r["outcomes"].values())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("query", nargs="?", default="")
    cli.add_argument("--exclude", action="append", default=[])
    cli.add_argument("--contest")
    cli.add_argument("--panel", choices=PANELS)
    cli.add_argument("--direction", choices=DIRECTIONS)
    cli.add_argument("--limit", type=int, default=8)
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args()
    try:
        results = search(args.query, exclude=args.exclude, contest=args.contest, panel=args.panel,
                         direction=args.direction, limit=args.limit)
    except ValueError as exc:
        cli.error(str(exc))
    if args.json:
        print(json.dumps({"evidence": "author_report", "results": results}, indent=2))
    else:
        print("# Team reports · unreplicated comparisons")
        for r in results:
            print(f"\n{r['contest']} #{r['rank']} · {r['method']} · normalized lines {r['lines']}")
            print(f"{r['change']} vs {r['control']}")
            print(" · ".join(f"{key} {value}" for key, value in r["outcomes"].items()))
            print(r["scope"])
            print(r["url"])
