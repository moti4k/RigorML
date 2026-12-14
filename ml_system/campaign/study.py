"""Connect an observed problem to mechanisms, ranked comparisons, code sites and contrary evidence."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re

from . import effects, notebooks, solutions
from .expanded import Expanded
from .. import trading

ROOT = effects.ROOT
CARDS = ROOT / "transfer-c110.tsv"
CHECKS = ROOT / "chains-c110.json"
CHAINS = ROOT / "chains-c110.jsonl.gz"
DOMAINS = {
    "behavior": r"imitat|copy.trad|strategy matching|behavioral clon|повтор.*сдел|копирован.*стратег|имитац|поведен.*трейд|мэтчинг|мэчтинг",
    "timeseries": r"time.?series|forecast|horizon|demand|seasonal|temporal|временн\w* ряд|спрос|по дням|временной ряд|сезонно|горизонт",
    "probability": r"brier|log.?loss|probabilit|reliability|calibrat|вероятност|калибров",
    "geometry": r"multicollin|collinear|nonlinear|singular value|svd|pca|нелинейн|линейн\w* алгебр|связ[ьи]|зависимост",
    "shift": r"regime|shift|drift|nonstationar|сдвиг|нестационар|режим|дрейф",
    "table": r"tabular|categorical|churn|credit|таблич|отток|кредит|категориальн",
    "vision": r"vision|images?|segmentat|pixel|mri|изображ|сегментац|рентген",
    "audio": r"audio|birdsong|sound|speech|акустик|аудио|зву[кч]|реч[ьи]",
    "text": r"text|sentiment|nlp|reviews?|spam|текст|отзыв|спам",
    "retrieval": r"retriev|rerank|search engine|recommen|ранжир|поиск\w* документ|рекоменд|\brag\b",
    "generation": r"\b(llm|rag|ллм|gpt|lora)\b|language model|генераци\w* (ответ|текст)|языков\w* модел",
    "graph": r"node classification|graph neural|graph learning|link prediction|\bgnn\b|графов|графа по узл|на граф|связи узлов",
}
CASES = {
    "hft": ["optiver-trading-at-the-close", "optiver-realized-volatility-prediction", "jane-street-market-prediction"],
    "onchain": ["drw-crypto-market-prediction", "g-research-crypto-forecasting"],
    "binary": ["jane-street-real-time-market-data-forecasting", "ubiquant-market-prediction"],
    "trading": ["jane-street-market-prediction", "ubiquant-market-prediction", "g-research-crypto-forecasting"],
    "timeseries": ["m5-forecasting-accuracy", "store-sales-time-series-forecasting", "rossmann-store-sales"],
    "vision": ["rsna-2024-lumbar-spine-degenerative-classification", "hubmap-kidney-segmentation"],
    "audio": ["birdclef-2025", "birdclef-2024"],
    "retrieval": ["otto-recommender-system", "learning-equality-curriculum-recommendations"],
    "generation": ["lmsys-chatbot-arena", "llm-detect-ai-generated-text"],
    "text": ["commonlitreadabilityprize", "jigsaw-toxic-comment-classification-challenge"],
    "table": ["home-credit-default-risk", "amex-default-prediction"],
    "probability": ["otto-group-product-classification-challenge", "home-credit-default-risk"],
    "graph": ["otto-recommender-system"],
    "geometry": ["santander-customer-transaction-prediction"],
    "shift": ["jane-street-real-time-market-data-forecasting"],
}
ANALOGIES = {
    "hft": ("queueing", "Queue changes reflect arrivals, trades and cancellations. Compare equally long wall-time and event-count windows.",
            "A queue-size decrease may be a cancellation. A book snapshot is insufficient to identify fills."),
    "onchain": ("survival analysis", "Model time to inclusion with expiry as a competing outcome, stratified by congestion.",
                "A successful-swap archive omits failed submissions and never-listed tokens."),
    "binary": ("forecast verification", "Use conditional expectation as a benchmark. Separate reliability from resolution by event family.",
               "Correlated outcomes and varying settlement dates invalidate row-level independence."),
    "timeseries": ("signal processing", "Separate trend and periodic residuals against a seasonal copy at matched release dates.",
                   "A stable frequency in the whole series may disappear in a trailing window."),
    "probability": ("conditional variance", "Compare raw probabilities to a calibration map learned on separate rows.",
                    "Improved calibration in a broad bin may hide poor resolution across subgroups."),
    "vision": ("sampling theory", "Test antialiasing on resize using the same crop and native-resolution masks.",
               "Small structures can be destroyed by resampling."),
    "audio": ("computer vision", "Treat a spectrogram as a grid. Test time and frequency masks separately.",
              "The axes are not interchangeable. Time reversal and pitch shifts may change labels."),
    "text": ("information retrieval", "Compare phrases to subword features under held authors and templates.",
             "A lexical match may encode source identity alone."),
    "retrieval": ("two-stage screening", "Measure recall lost before reranking with a fixed corpus and candidate budget.",
                  "An unreachable relevant item cannot be recovered by a better reranker."),
    "behavior": ("imitation learning", "Learn observable actions conditional on prior state and compare to matched inactivity.",
                 "Many policies can explain the same fills. Inventory, cancellations and private inputs may be missing."),
    "shift": ("two-sample testing", "Compare adjacent windows within a historical regime before testing a new one.",
              "Distribution mismatch does not identify a target mechanism."),
    "generation": ("evidence retrieval", "Remove supporting passages and measure changes in individual supported claims.",
                   "A shorter output can inflate a precision-only evaluation."),
    "graph": ("spatial blocking", "Hold out whole neighborhoods and compare to degree-preserving edge permutations.",
              "Repeated nodes can leak identifiers even with different edge labels."),
    "trading": ("forecast evaluation", "Keep a shadow portfolio of all eligible opportunities at the same clock.",
                "Trading only observed fills changes the population and may bias the comparison."),
    "table": ("matrix conditioning", "Check redundant columns and perturb them jointly before proposing dimensionality reduction.",
              "Low variance does not imply low predictive value."),
}


def routes(text, *, time=None, metric="", geometry=None):
    tracks = trading.market_tracks(text)
    result = [t for t in tracks if t in {"hft", "onchain", "binary"}]
    if tracks:
        result.append("trading")
        if "llm" in tracks:
            result.append("generation")
    query = text.casefold() + " " + metric.casefold()
    result.extend(key for key, pattern in DOMAINS.items() if re.search(pattern, query))
    if time:
        result.append("timeseries")
    if geometry:
        if any(c["unseen_rows"] for c in geometry["state_shift"].values()):
            result.append("shift")
        if any(r["flags"] for r in geometry["associations"]):
            result.append("geometry")
    return list(dict.fromkeys(result or ["table"]))


@lru_cache(maxsize=1)
def library():
    with CARDS.open(encoding="utf-8") as file:
        records = list(csv.DictReader(file, delimiter="\t"))
    if len({r["id"] for r in records}) != len(records) or any(
            len(r) != 9 or not all(r.values()) or not r["url"].startswith("https://") for r in records):
        raise ValueError("Invalid transfer library")
    return records


def choose(domains, have):
    queue = []
    for r in library():
        matches = [i for i, d in enumerate(domains) if d in r["routes"].split()]
        if not matches and r["routes"] != "all":
            continue
        missing = sorted(set(r["requires"].split()) - set(have))
        queue.append((min(matches, default=len(domains)), bool(missing),
                      dict(**r, missing=missing, status="needs_inputs" if missing else "check_design")))
    return [r for _, _, r in sorted(queue, key=lambda x: (x[0], x[1], len(x[2]["routes"].split())))]


def team_comparisons(domains, exclude, limit=3, contests=None):
    """Compare mentions within one contest only. Never assign a score to a component."""
    results = []
    contests = contests or list(dict.fromkeys(k for d in domains for k in CASES.get(d, [])))
    for slug in contests:
        rows = [r for r in solutions.search(contest=slug, kind="primary", exclude=exclude, limit=40)
                if r["rank"] <= 10 and r["methods"]]
        pairs = []
        for i, a in enumerate(rows):
            for b in rows[i+1:]:
                # A rank can have several posts.
                if a["rank"] == b["rank"]:
                    continue
                left, right = [{k for k, v in r["mentions"].items() if not v["caution"]} for r in (a, b)]
                if left and right and left ^ right:
                    pairs.append((len(left & right), min(len(left-right), len(right-left)), a, b, left, right))
        if not pairs:
            continue
        _, _, a, b, left, right = max(pairs, key=lambda p: p[:2])
        refs = [dict(rank=r["rank"], url=r["url"], sites={k: v["line"] for k, v in r["mentions"].items()
                                                         if not v["caution"]}) for r in (a, b)]
        key = sorted(left ^ right)[0]
        results.append(dict(contest=slug, teams=refs, shared=sorted(left & right),
                            mentioned_only_in_first=sorted(left-right), mentioned_only_in_second=sorted(right-left),
                            test=solutions.catalog()[1][key]["test"],
                            warning="Text mentions only. Silence in a writeup does not establish absence or causality."))
        if len(results) >= limit:
            break
    return results


def chains(db, *, contests=(), exclude=(), query="", limit=4, flags_only=False):
    pin = json.loads(CHECKS.read_text())
    raw = CHAINS.read_bytes()
    if sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError("Changed chain index")
    hidden = db._hidden(exclude)
    words = {w for w in re.findall("[a-z_]+", query.lower())}
    result = []
    seen = set()
    for line in gzip.decompress(raw).splitlines():
        item = json.loads(line)
        i = db.ids[item["id"]]
        if i in hidden:
            continue
        row = db._get(i)
        src = next(s for s in (row["canonical"], *row["matches"]) if s.get("version") == item["version"])
        if contests and not set(contests).intersection(src["contests"]):
            continue
        if flags_only and not item["checks"]:
            continue
        paths = []
        for cell, chain in item["chains"]:
            methods = tuple(node[0] for node in chain)
            if (not words or words <= set(methods)) and methods not in seen:
                paths.append(dict(cell=cell, calls=chain))
                seen.add(methods)
            if len(paths) == 3:
                break
        if not paths and (words or not item["checks"]):
            continue
        result.append(dict(id=item["id"], contests=src["contests"], url=notebooks.link(src),
                           author_ranks=src["ranks"], paths=paths, review_sites=item["checks"][:5]))
        if len(result) >= limit:
            break
    return result


def recent_evidence(domains):
    """Concrete failures stay visible beside ideas. Never use these outcomes as search scores."""
    results = []
    if "hft" in domains:
        quotes = json.loads((ROOT.parent / "system/quotes-c111.json").read_text())
        items = [v["scenarios"][0] for v in quotes.values()]
        total = sum(v["evaluated"] for v in items)
        def mean(key):
            return sum(v["results"]["queue"][key]*v["evaluated"] for v in items)/total
        results.append(dict(study="C111", opportunities=total, signed_mid_bps=mean("signed_mid_bps"),
                            crossing_bps=mean("cross_bps"), scope="One day of quotes. No observed fills."))
    if set(domains) & {"timeseries", "geometry", "table", "shift", "text"}:
        panels = json.loads((ROOT.parent / "system/challenge/results.json").read_text())["panels"]
        names = [k for k in panels if (("timeseries" in domains or "shift" in domains) and
                 panels[k]["split"] == "time") or ("text" in domains and k.startswith(("sms", "amazon", "youtube")))
                 or (set(domains) & {"geometry", "table"} and panels[k]["split"] != "time"
                     and not k.startswith(("sms", "amazon", "youtube")))]
        results.append(dict(study="C109", audit_gains={k: panels[k]["audit"]["gain"] for k in names},
                            scope="Different metrics. Zero means the original was retained. No pooling."))
    return results


def observations(db, contests, exclude):
    records = {r["version"]: r for r in map(json.loads, gzip.decompress(CHAINS.read_bytes()).splitlines())}
    hidden = db._hidden(exclude)
    result = []
    with (ROOT / "review-c110.tsv").open(encoding="utf-8") as file:
        for record in csv.DictReader(file, delimiter="\t"):
            v = int(record["version"])
            i = db.ids[records[v]["id"]]
            if i in hidden:
                continue
            row = db._get(i)
            src = next(s for s in [row["canonical"], *row["matches"]] if s.get("version") == v)
            if set(src["contests"]).intersection(contests):
                result.append({**record, "url": notebooks.link(src), "sha256": src["sha256"],
                               "contests": src["contests"]})
    return result


def agenda(geometry, tests, cards):
    """Rank the next observations without turning descriptive EDA into an optimizer."""
    output = []
    if geometry:
        rows = geometry["associations"]
        for flag, action in [("inspect_target_proxy", "Trace release time and regenerate the feature with future inputs changed."),
                             ("inspect_sign_reversal", "Compare a shared slope to a state interaction on later blocks."),
                             ("inspect_nonlinearity", "Test a low-complexity spline against the raw linear term.")]:
            hits = [r["column"] for r in rows if flag in r["flags"]]
            if hits:
                output.append(dict(source="development", clue=flag, columns=hits, test=action))
        issues = [k for k, s in geometry["state_shift"].items() if s["unseen_rows"]]
        if issues:
            output.append(dict(source="development", clue="new_states", columns=issues,
                               test="Predeclare discrete support columns. Compare unknown-state fallback on later origins."))
        original = geometry.get("original_errors")
        if original:
            unstable = [k for k, s in original["slices"].items() if s["rows"] >= 8 and
                        s["mean_loss"] > original["mean_loss"] * 1.25]
            if unstable:
                output.append(dict(source="control_oof", clue="concentrated_error", slices=unstable,
                                   test="Estimate slice support, then hold one entire regime out and rerun the original."))
    output.append(dict(source="independent", clue="negative_control",
                       test="Keep the first model. Break one suspected information channel with a within-block "
                            "permutation and test whether later performance changes."))
    if tests:
        output.append(dict(source="analogy", **tests[0]))
    ready = next((r for r in cards if not r["missing"] and r["routes"] != "all"), None)
    if ready:
        output.append(dict(source="transfer", mechanism=ready["id"], test=ready["change"],
                           control=ready["control"], reject=ready["reject"]))
    return output


def build(text, *, db=None, exclude=(), have=(), metric="", time=None, geometry=None, limit=4, contest=None):
    if not text.strip() or not 1 <= limit <= 20:
        raise ValueError("Provide a task and choose 1 to 20 examples")
    db = db or Expanded()
    domains = routes(text, time=time, metric=metric, geometry=geometry)
    cards = choose(domains, have)
    cases = ([notebooks.scope(contest)] if contest else
             list(dict.fromkeys(k for d in domains for k in CASES.get(d, []))))
    if "timeseries" in domains and not contest:
        cases.append("godaddy-microbusiness-density-forecasting")
    if "hft" in domains and not contest:
        cases.append("jane-street-real-time-market-data-forecasting")
    methods = list(dict.fromkeys(c["method"] for c in cards))
    examples = []
    for m in methods:
        candidates = db.search(method=m, direct=True, exclude=exclude, contest=contest, limit=12)
        if not candidates:
            candidates = db.search(method=m, exclude=exclude, contest=contest, limit=4)
        if not candidates:
            continue
        def rank(candidate):
            return (not bool(set(candidate["contests"]) & set(cases)), not bool(candidate["edges"]))
        hit = min(candidates, key=rank)
        row = db.get(hit["id"], exclude)
        actual = next(notebooks.paths(row, 2, m), None)
        examples.append(dict(method=m, id=hit["id"], sites=hit["sites"], url=hit["url"], contests=hit["contests"],
                             author_matches=hit["author_matches"][:2], dependency=list(actual[0]) if actual else None,
                             role="code analogy" if not set(hit["contests"]).intersection(cases) else "related contest"))
        if len(examples) >= limit:
            break
    # Keep contradictory reports, not a popularity-weighted positive average.
    matched = [r for r in effects.search(exclude=exclude, limit=10000)
               if r["contest"] in cases or (not contest and r["method"] in methods)]
    matched.sort(key=lambda r: (r["contest"] not in cases, "worse" not in r["outcomes"].values()))
    tests = [dict(route=k, mapping=ANALOGIES[k][0], test=ANALOGIES[k][1],
                  limit=ANALOGIES[k][2]) for k in domains if k in ANALOGIES]
    scope = ["A code match shows syntax. An author rank is distinct from a contest placement.",
             "An analogy is a proposed test. An attributed report is not an independent replication.",
             "Freeze the original model and its cost first. Open confirmation once for one candidate.",
             "Pair a data-derived idea with a mechanism from another domain. Record a competing explanation."]
    if contest:
        comparisons = team_comparisons([], exclude, limit=limit, contests=cases)
    else:
        comparisons = team_comparisons(domains, exclude, limit=limit)
    leads = []
    if not exclude and not contest and "onchain" in domains:
        leads.append(dict(kind="unverified_lead", url="https://t.me/s/raydium/282",
                          original="https://twitter.com/RaydiumProtocol/status/1658790034852687872",
                          test="An operator report suggests API load. Compare independent RPC receipt times, "
                               "endpoint health and chain progress before attributing a feed gap to congestion."))
    return dict(task=text, agenda=agenda(geometry, tests, cards), leads=leads, routes=domains, declared=sorted(set(have)), excluded=sorted(set(exclude)),
                library_sha256=sha256(CARDS.read_bytes()).hexdigest(), rules=scope,
                structure=geometry, cards=cards, analogies=tests, comparisons=comparisons,
                code=examples, chains=chains(db, contests=cases, exclude=exclude, limit=limit) if cases else [],
                reviews=observations(db, cases, exclude) if cases else [], reported=matched[:limit],
                measured=[] if exclude or contest else recent_evidence(domains))


def coverage(db):
    posts = [r for r in solutions.catalog()[0] if r["kind"] == "primary" and r["rank"] <= 10]
    contests = Counter(r["contest"] for r in posts)
    comparisons = team_comparisons([], [], limit=len(contests), contests=sorted(contests))
    return dict(notebooks=db.report["combined"], contests_with_contrasts=len(comparisons), author_sample=db.report["supplement"],
                chain_scan=json.loads(CHECKS.read_text()), cards=len(library()),
                sources=dict(Counter(r["kind"] for r in library())), top_ten_posts=len(posts),
                top_ten_contests=len(contests), postings_with_multiple_ranks=sum(
                    len({r["rank"] for r in posts if r["contest"] == c}) > 1 for c in contests))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?")
    parser.add_argument("--csv", type=Path, help="Development data only")
    for option in ("target", "time", "group", "metric", "contest", "calls"):
        parser.add_argument("--"+option)
    parser.add_argument("--classification", action="store_true")
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--have", action="append", default=[])
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--contrasts", action="store_true", help="Compare distinct top-ten ranks in every eligible contest")
    parser.add_argument("--review-sites", action="store_true")
    args = parser.parse_args()
    db = Expanded()
    if args.stats:
        result = coverage(db)
    elif args.contrasts:
        cases = ([args.contest] if args.contest else sorted(
            {r["contest"] for r in solutions.catalog()[0] if r["kind"] == "primary"}))
        result = team_comparisons([], args.exclude, limit=len(cases), contests=cases)
    elif args.calls or args.review_sites:
        if not 1 <= args.limit <= 200:
            parser.error("Choose 1 to 200 examples")
        result = chains(db, query=args.calls or "", contests=[args.contest] if args.contest else [],
                        exclude=args.exclude, flags_only=args.review_sites, limit=args.limit)
    else:
        if not args.task:
            parser.error("Supply a task or --stats")
        geometry = None
        if args.csv:
            if not args.target:
                parser.error("--csv needs --target")
            import pandas as pd
            from ..structure import analyze
            from ..task import CLASSIFICATION
            geometry = analyze(pd.read_csv(args.csv), args.target, time=args.time, group=args.group,
                               classification=args.classification or args.metric in CLASSIFICATION)
            args.have.extend(["development", "target"])
            if geometry["numeric_total"]:
                args.have.append("numeric")
            if args.time:
                args.have.append("ordered")
        result = build(args.task, db=db, exclude=args.exclude, have=args.have, time=args.time, metric=args.metric or "",
                       geometry=geometry, limit=args.limit, contest=args.contest)
    if args.html:
        if not isinstance(result, dict) or "cards" not in result or "routes" not in result:
            parser.error("HTML requires a task brief")
        with args.html.open("x", encoding="utf-8") as output:
            output.write(render(result))
    print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))


def render(report):
    """Portable evidence map. Dynamic values are escaped and text carries every relationship."""
    def safe(value):
        return escape(str(value), quote=True)

    def link(row, label):
        url = row["url"]
        if not url.startswith("https://"):
            raise ValueError("Invalid source URL")
        return f'<a href="{safe(url)}" rel="noreferrer">{safe(label)} ↗</a>'

    def flow(values):
        return '<div class="flow">' + '<b aria-hidden="true">→</b>'.join(
            f'<span>{safe(v)}</span>' for v in values) + '</div>'

    def show(items):
        return ", ".join(sorted(items)) or "No shared mention recorded"

    sections = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>RigorML · Research notebook</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f8f7f3;color:#19343b;font:16px/1.53 -apple-system,BlinkMacSystemFont,Arial,sans-serif}
main{width:min(1100px,93%);margin:38px auto 70px}header{border-top:5px solid #08786d;padding:18px 0}
h1{font-size:clamp(28px,4vw,47px);letter-spacing:-.032em;line-height:1.13;max-width:950px;margin:.45em 0}
h2{font-size:23px;margin:32px 0 12px;border-top:1px solid #c9d4cd;padding-top:16px}
h3{margin:6px 0;font-size:19px}article,details{padding:18px 20px;background:white;border:1px solid #d5dad5;border-radius:12px;break-inside:avoid}
article p{margin:8px 0}article strong{color:#87461e}article:last-child{margin-bottom:0}
.flow,.grid{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.flow span{padding:5px 10px;background:#dff3ea;border-radius:5px;color:#0b594d}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));align-items:stretch;gap:12px}
a{color:#006a65;text-underline-offset:3px}small{color:#4d6265;letter-spacing:.03em}
summary{cursor:pointer;font-weight:650}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}
article,header{overflow-wrap:anywhere}details{margin-top:10px}code{color:#5d3626}
</style><main><header><small>RIGORML &nbsp; / &nbsp; RESEARCH NOTEBOOK</small>''',
                f'<h1>{safe(report["task"])}</h1>', flow(["Original model", "Development evidence",
                     "One challenger", "Confirmation", "Audit"]), '</header>',
                f'<small>{safe(show(report["routes"]))} · proposals require local measurement</small>']
    if report["structure"]:
        eda = report["structure"]
        flags = [f'{r["column"]} / {", ".join(r["flags"])}' for r in eda["associations"] if r["flags"]]
        flags += [f'{k} / {v["unseen_rows"]} rows with unseen states' for k, v in eda["state_shift"].items()
                  if v["unseen_rows"]]
        sections += ["<h2>Development evidence</h2>", f'<p>{eda["rows"]:,} rows · {eda["unique_units"]:,} units</p>',
                     f'<p>{safe(" · ".join(flags[:8]) or "No screening flag was raised on the sample.")}</p>',
                     '<details><summary>Diagnostics and limits</summary><pre>' +
                     safe(json.dumps(eda, indent=2, ensure_ascii=False)) + '</pre></details>']
    sections.append("<h2>Next checks</h2><div class='grid'>")
    for step in report["agenda"]:
        match = step.get("columns", step.get("slices", []))
        label = step.get("clue", step.get("mechanism", step.get("mapping", "")))
        caption = " · ".join(v.replace("_", " ").replace("-", " ").capitalize()
                             for v in (step["source"], label) if v)
        sections.append(f'<article><small>{safe(caption)}</small>'
                        f'<p>{safe(step["test"])}</p><small>{safe(", ".join(match))}</small></article>')
    sections.append("</div>")
    if report["measured"]:
        sections += ['<h2>Earlier measurements</h2>', '<div class="grid">']
        for r in report["measured"]:
            body = {k: v for k, v in r.items() if k not in {"study", "scope"}}
            sections.append(f'<article><b>{safe(r["study"])}</b> · {safe(r["scope"])}'
                            f'<pre>{safe(json.dumps(body, indent=2))}</pre></article>')
        sections.append("</div>")
    sections.append('<h2>Mechanisms and rejection rules</h2><div class="grid">')
    for card in report["cards"]:
        need = "Needs " + ", ".join(card["missing"]) if card["missing"] else "Verify declared inputs"
        sections.append(f'<article><small>{safe(need)}</small><h3>{safe(card["id"].replace("-", " ").capitalize())}</h3>'
                        f'<p>{safe(card["change"])}</p><p><b>Control</b> · {safe(card["control"])}</p>'
                        f'<p><strong>Check</strong> · {safe(card["reject"])}</p>{link(card, card["kind"])}</article>')
    sections.append("</div>")
    if report["analogies"]:
        sections.append("<h2>What could transfer?</h2>")
        for a in report["analogies"]:
            sections.append(f'<p><b>{safe(a["mapping"])}</b> · {safe(a["test"])} {safe(a["limit"])}</p>')
    if report["comparisons"]:
        sections.append('<h2>Same contest, different accounts</h2><div class="grid">')
        for c in report["comparisons"]:
            sections.append(f'<article><h3>{safe(c["contest"])}</h3><p>{safe(show(c["shared"]))}</p>')
            for t, k in zip(c["teams"], ("first", "second")):
                terms = c["mentioned_only_in_"+k]
                sections.append(f'<p>{link(t, "Rank "+str(t["rank"]))} · {safe(", ".join(terms) or "No unique mention")}</p>')
            sections.append(f'<p>{safe(c["test"])}</p><small>{safe(c["warning"])}</small></article>')
        sections.append("</div>")
    sections.append('<h2>Code paths</h2><p>Syntax only. A call can occur in an unused branch or a failed experiment.</p>')
    for item in report["chains"]:
        sections.append(f'<article>{link(item, show(item["contests"]))}')
        for path in item["paths"]:
            sections.extend([f'<p><small>Cell {path["cell"]} · method and line</small></p>',
                             flow([f"{s[0]} · {s[1]}" for s in path["calls"]])])
        if item["review_sites"]:
            sections.append("<p>Inspect " + safe(show({r[0] for r in item["review_sites"]})) + "</p>")
        sections.append("</article>")
    for r in report["reviews"]:
        sections.append(f'<p>{link(r, "Cell "+r["cell"]+" / "+r["lines"])} · {safe(r["observation"])} {safe(r["test"])}</p>')
    if report["leads"]:
        sections.append("<h2>Unverified leads</h2>")
        for lead in report["leads"]:
            sections.append(f'<p>{link(lead, "Operator note")} · {safe(lead["test"])}</p>')
    for title, key in [("Other code examples", "code"), ("Attributed outcomes", "reported"), ("Interpretation", "rules")]:
        sections.append(f'<details><summary>{title}</summary><pre>' +
                        safe(json.dumps(report[key], indent=2, ensure_ascii=False)) + '</pre></details>')
    return "".join(sections) + "</main></html>"


if __name__ == "__main__":
    main()
