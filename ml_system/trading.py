"""Offline market research, experiment routing and replay. No brokerage or model calls."""
import argparse
from collections import Counter
import csv
from datetime import date
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "skills/ml-trading/references/library.json"
KINDS = ("experiment", "docs", "study", "preprint", "code", "example", "report", "claim")
ALIASES = {
    "сделки": "trade", "сделок": "trade", "направление": "direction",
    "транзакции": "transaction", "подтверждение": "confirmation", "поток": "flow",
    "частичные": "partial", "отклонение": "rejection",
    "пассивная": "passive", "пассивное": "passive", "фрагментация": "fragmentation",
    "архив": "archive", "снимок": "snapshot", "получения": "receipt",
    "дисбаланс": "imbalance", "дисбаланса": "imbalance", "стакане": "lob",
    "цензура": "censoring", "цензурирование": "censoring", "выживаемость": "survival",
    "частичное": "partial", "исполнения": "execution", "исполнений": "fills",
    "неблагоприятный": "adverse", "отбор": "selection", "отмена": "cancellation",
    "вероятность": "probability", "задержки": "latency", "глубина": "depth",
    "глубины": "depth", "калибровка": "calibration", "порог": "threshold",
    "пороги": "threshold", "порогам": "threshold", "спред": "spread",
    "покрытие": "coverage", "интервалы": "intervals", "неопределенность": "uncertainty",
    "выплата": "payout", "выплаты": "payout", "разрешение": "resolution",
    "зависимость": "dependence", "ковариация": "covariance", "автокорреляция": "autocorrelation",
    "астра": "astra", "криптовалюте": "crypto", "криптоактивов": "crypto", "bitcoin": "crypto", "btc": "crypto", "eth": "crypto", "крипте": "crypto", "gpt": "llm", "ллм": "llm", "нейросеть": "neural",
    "очереди": "queue", "стакану": "lob", "заявки": "orders", "заявок": "orders",
    "meme": "memecoin", "ohlcv": "ohlc", "бэктест": "backtest", "бэктеста": "backtest",
    "ассеты": "assets", "риск": "risk", "просадка": "drawdown", "плечо": "margin",
    "высокочастотный": "hft", "стакан": "lob", "стакана": "lob", "orderbook": "lob",
    "очередь": "queue", "задержка": "latency", "исполнение": "execution",
    "комиссии": "fees", "проскальзывание": "slippage", "свечи": "ohlc", "касание": "barriers",
    "крипта": "crypto", "крипто": "crypto", "криптовалюты": "crypto",
    "криптовалют": "crypto", "спот": "spot", "фьючерсы": "futures",
    "фандинг": "funding", "perps": "perpetual", "perp": "perpetual",
    "полимаркет": "polymarket", "калши": "kalshi", "мемкоины": "memecoin",
    "акций": "stocks", "акции": "stocks", "мемкоинах": "memecoin", "мемкоинов": "memecoin",
    "мемкоин": "memecoin", "солана": "solana", "солане": "solana", "микроструктура": "lob",
    "микроструктуры": "lob", "микроструктуру": "lob", "microstructure": "lob", "memecoins": "memecoin", "сигнал": "signal",
    "полимаркете": "polymarket", "арбитраж": "arbitrage", "скальпинг": "hft",
    "лимитка": "limit", "рынки": "markets", "предсказаний": "prediction",
    "моментум": "momentum", "тренд": "trend", "волатильность": "volatility",
    "волатильности": "volatility", "переобучение": "overfit", "утечка": "leakage",
}
TRACKS = {
    "llm": ("astra llm agent debate".split(), "point_in_time prompts outcomes",
            "Compare blinded probabilities with a simple rule and 0.5 on every decision.",
            "Check model identity, tool calls, repeated generations and publication cutoffs."),
    "spot": ("spot crypto momentum trend reversal volatility allocation equities stocks".split(), "daily_closes",
             "trading rules. Compare timing and selection at matched exposure.",
             "Reject stale inputs and check dead listings, turnover and forced liquidation."),
    "limits": ("ohlc barriers limit".split(), "ohlc orders",
               "trading barriers. Bound possible paths from full UTC daily bars.",
               "Check availability, resting side, gaps, ambiguous paths and maturity."),
    "hft": ("hft queue lob latency".split(), "book trades receipt_clock latency fees",
            "Measure delayed taker markouts against spread only. Bracket maker queue assumptions separately.",
            "Require cancel delays, order lifetime and held execution logs for fill claims."),
    "binary": ("kalshi polymarket prediction".split(), "rulebook book settlement fees fills",
               "Audit the binary ledger. Compare all-opportunity Brier with the midpoint and reconcile net cash.",
               "Check equivalent settlement, partial fills, event grouping and dispute timing."),
    "perpetual": ("funding perpetual basis".split(), "book fees funding_history marks margin borrow",
                  "Compare a hedged position to the same schedule without funding selection.",
                  "Verify contract units, settlement eligibility and intraperiod margin breaches."),
    "onchain": ("amm memecoin solana defi".split(), "launches swaps pool_state finality fees",
                "Compare launch cohorts including dead tokens, conditional on feasible round trips.",
                "Group issuers, model inclusion delay, adverse ordering, failed sales and priority fees."),
}
INPUTS = sorted({x for _, required, _, _ in TRACKS.values() for x in required.split()})


def unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate JSON key")
    return obj


def load(raw):
    def reject(s):
        raise ValueError(f"Invalid numeric constant {s}")
    obj = json.loads(raw, object_pairs_hook=unique, parse_constant=reject)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def validate_contrast(item):
    comparison = item["contrast"]
    files = comparison["files"]
    if (item["kind"] != "code" or len(files) < 2 or not comparison["scope"].strip()
            or item["url"] != files[0]["url"]):
        raise ValueError("A comparison needs two code observations and a scope")
    observations = set()
    for ref in files:
        start, end = ref["span"]
        url = ref["url"]
        if (type(start) is not int or type(end) is not int or not 1 <= start <= end
                or not re.fullmatch(r"https://github[.]com/[^/]+/[^/]+/blob/[0-9a-f]{40}/[^?#]+(?:#L[0-9]+-L[0-9]+)?", url)
                or not re.fullmatch(r"[a-f0-9]{64}", ref["sha256"])
                or not ref["observation"].strip()):
            raise ValueError("Invalid source location or digest")
        notebook = url.endswith(".ipynb")
        if (ref["view"] != ("code cells" if notebook else "file")
                or (not notebook and not url.endswith(f"#L{start}-L{end}"))):
            raise ValueError("Source span does not match the cited view")
        observations.add((ref["sha256"], start, end))
    if len(observations) != len(files):
        raise ValueError("Duplicate observation in comparison")


def library():
    raw = LIBRARY.read_bytes()
    records = load(raw)["sources"]
    seen = set()
    for item in records:
        if item["kind"] not in KINDS or item["id"] in seen or not item["tags"]:
            raise ValueError(f"Bad catalog entry {item['id']}")
        seen.add(item["id"])
        if "contrast" in item:
            validate_contrast(item)
        for url in (item["url"], item.get("implementation", item["url"])):
            parsed = urlparse(url)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username:
                raise ValueError("Expected public source link")
        if not all(item[k].strip() for k in ("mechanism", "control", "reject_if")):
            raise ValueError("Missing test or falsifier")
    return records, sha256(raw).hexdigest()


def tokens(text):
    text = re.sub(r"\border[\s-]+book\b", "lob", text.lower())
    return {ALIASES.get(w, w) for w in re.findall(r"[\w]+", text) if len(w) > 1} - {
        "and", "by", "or", "with", "of", "an", "to", "for", "the", "in", "on", "at", "на", "для", "по",
    }


def search(records, query, kinds=(), claims=False, limit=5):
    q = tokens(query)
    if limit < 1:
        raise ValueError("Limit must be positive")
    hits = []
    for item in records:
        kind = item["kind"]
        if (kinds and kind not in kinds) or (kind == "claim" and not claims and kind not in kinds):
            continue
        direct = tokens(item["id"]) | tokens(" ".join(item["tags"]))
        body = tokens(" ".join(item[x] for x in ("mechanism", "control", "reject_if")))
        if "contrast" in item:
            body |= tokens(" ".join(ref["observation"] for ref in item["contrast"]["files"]))
        matched = q & (direct | body)
        if q and not matched:
            continue
        score = 5 * len(q & direct) + len(matched) + 10 * (query.strip().lower() == item["id"])
        hits.append(((-score, KINDS.index(kind), item["id"]), item))
    return [card for _, card in sorted(hits)[:limit]]


def market_tracks(query):
    # Generic forecasting, inventory, grants and retail baskets also use market vocabulary.
    words = tokens(query)
    specific = {"trading", "трейдинг", "трейдинга", "backtest", "crypto", "lob", "hft", "ohlc",
                "polymarket", "kalshi", "amm", "memecoin", "solana", "defi", "equities", "stocks"}
    if words & specific:
        return select_tracks(query) or ["spot"]
    if re.search(r"\b(prediction markets?|рын(?:ок|ке|ки) предсказаний|funding rates?|"
                 r"perpetual (?:futures?|swaps?|basis)|stock market|market (?:returns?|volatility))\b",
                 query.casefold().replace("-", " ")):
        return select_tracks(query) or ["spot"]
    return []


def select_tracks(query):
    q = tokens(query)
    names = [name for name, (hints, *_) in TRACKS.items() if q.intersection(hints)]
    if "llm" in names and not q.intersection({"llm", "astra", "debate"}):
        names.remove("llm")
    if "binary" in names and not q.intersection({"kalshi", "polymarket", "markets", "market", "binary"}):
        names.remove("binary")
    if "hft" in names and "binary" in names and not q.intersection({"hft", "queue", "latency"}):
        names.remove("hft")
    if ("spot" in names and "spot" not in q
            and set(names).intersection({"perpetual", "hft", "onchain", "binary", "limits"})):
        names.remove("spot")
    return names


def plan(query, tracks, have, limit=4):
    records, checksum = library()
    scopes = list(dict.fromkeys(tracks or select_tracks(query)))
    if not scopes or not query.strip():
        raise ValueError("Provide the task and choose --track explicitly for an ambiguous brief")
    checks = []
    for name in scopes:
        hints, required, test, gate = TRACKS[name]
        missing = sorted(set(required.split()) - set(have))
        checks.append(dict(track=name, missing=missing, status="needs_data" if missing else "check_inputs",
                           comparison=test, falsifier=gate,
                           reading=[r["id"] for r in search(records, " ".join(hints), limit=2)]))
    return dict(task=query, catalog_sha256=checksum, declared=sorted(set(have)), checks=checks,
                evidence=search(records, query, limit=limit),
                next_step="Confirm clocks, units and coverage. Register one comparison before evaluation.",
                scope="Planning only. Declared inputs have not been independently verified.")


def verify():
    from benchmarks.system import trading_panel, strategy_transfer, timing_transfer
    from benchmarks.system.barrier_audit import RESULTS
    records, digest = library()
    base = RESULTS.parent
    pins = load((base / "trading-hashes.json").read_bytes())
    files = {"trading-c91.json", *(f"trading-c{n}-results.json" for n in range(91, 95))}
    if set(pins) != files or any(sha256((base / name).read_bytes()).hexdigest() != pins[name] for name in files):
        raise ValueError("Study receipt checksum mismatch")
    transitions = load(RESULTS.read_bytes())
    cases = transitions["cases"]
    if (Counter(v[1] for v in cases.values()) != transitions["statuses"]
            or Counter(f"{v[0]} to {v[1]}" for v in cases.values()) != transitions["transition"]
            or sum(v[2] for v in cases.values()) != transitions["certain_targets"]
            or sum(v[3] for v in cases.values()) != transitions["possible_targets"]):
        raise ValueError("Invalid C92 event bounds")
    return dict(catalog_sha256=digest, records=len(records), kinds=dict(Counter(r["kind"] for r in records)),
                implementations=sum("implementation" in r for r in records),
                c91_brier=trading_panel.verify()["paired_brier"], c92_calls=len(cases),
                c93_passed=[a for a, s in strategy_transfer.verify().items() if s["passed"]],
                c94_passed=all(w["passed"] for w in timing_transfer.verify()),
                scope="Offline receipts, paired statistics and counts. Use raw replay for price and feature checks.")


def contrast_results(records, checksum, root=ROOT / "benchmarks/system/auto/contrasts"):
    """Fail closed on changed reports while leaving the source search usable."""
    path = root / "index.json"
    try:
        index = load(path.read_bytes())
        if (index["sources"] != checksum
                or set(index["reports"]) != {"results.json", "peers.json"}
                or any(sha256((root / key).read_bytes()).hexdigest() != h for key, h in index["reports"].items())
                or set(index["entries"]) != {r["id"] for r in records}):
            return {}
        # A new library may append literature while preserving the original study byte for byte.
        if "original_catalog" in index:
            pin = index["original_catalog"]
            current = LIBRARY.read_bytes()
            if sha256(current).hexdigest() != checksum:
                return {}
            prior = load(current)["sources"][:pin["records"]]
            subset = {"as_of": pin["as_of"], "sources": prior}
            encoded = (json.dumps(subset, ensure_ascii=False, indent=2) + "\n").encode()
            if (sha256(encoded).hexdigest() != pin["sha256"]
                    or load((root / "results.json").read_bytes())["library"] != pin["sha256"]
                    or {r["id"]: r for r in prior if "contrast" in r} != {r["id"]: r for r in records}):
                return {}
        return index["entries"]
    except (OSError, KeyError, TypeError, ValueError):
        return {}


def run(opt):
    if opt.action == "research":
        records, checksum = library()
        if opt.paired:
            records = [r for r in records if "contrast" in r]
            results = contrast_results(records, checksum)
            records = [
                dict(r, local_check=results.get(r["id"], {"scope": "missing or changed report"}))
                for r in records
            ]
        cards = search(records, opt.query, opt.kind, opt.include_claims, opt.limit)
        if opt.json:
            return dict(catalog_sha256=checksum, results=cards)
        if not cards:
            print("No matching cards.")
        for card in cards:
            print(f"\n[{card['kind']}] {card['id']}  {card['url']}")
            if "implementation" in card:
                print("  Code  " + card["implementation"])
            print("  " + card["mechanism"])
            if "contrast" in card:
                for ref in card["contrast"]["files"]:
                    start, end = ref["span"]
                    print(f"  {ref['view']} {start}–{end}  {ref['observation']}  {ref['url']}")
                print("  Scope  " + card["contrast"]["scope"])
            if "local_check" in card:
                check = card["local_check"]
                print("  Local check (" + check["scope"] + ")  " + check.get("observation", ""))
                print("  See benchmarks/system/auto/contrasts/README.md for scope and controls.")
            print("  Control  " + card["control"])
            print("  Reject if  " + card["reject_if"])
        return None
    if opt.action == "plan":
        return plan(opt.query, opt.track, opt.have, opt.limit)
    if opt.action == "verify":
        return verify()
    raw = opt.file.read_bytes()
    if opt.action == "history":
        from . import trading_history
        points = trading_history.prices(load(raw), start=opt.start, cutoff=opt.cutoff, width=opt.width)
        # Keep the raw response hash out of model-facing features. It changes with settlement.
        return dict(points=points, scope="Archive observations only. Check receipt time separately.")
    if opt.action == "tape-audit":
        from . import tape_audit
        result = tape_audit.audit(load(raw))
    elif opt.action == "rank-audit":
        from . import rank_audit
        result = rank_audit.from_csv(raw, opt.k)
    elif opt.action == "barriers":
        from .trading_barriers import evaluate
        result = evaluate(load(raw))
    elif opt.action == "panel":
        from .trading_panel import evaluate
        result = evaluate(load(raw))
    else:
        from . import trading_rules
        data = trading_rules.load_csv(io.StringIO(raw.decode("utf-8-sig"), newline=""))
        result, _ = trading_rules.evaluate(*data, date.fromisoformat(opt.start))
    return dict(input_sha256=sha256(raw).hexdigest(), study=opt.action, result=result)


def main():
    parser = argparse.ArgumentParser(prog="python -m rigorml trading", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    research = sub.add_parser("research", help="Find mechanisms, controls, failure criteria and sources")
    research.add_argument("query", nargs="?", default="")
    research.add_argument("--kind", choices=KINDS, action="append", default=[])
    research.add_argument("--include-claims", action="store_true", help="Include unverified community accounts")
    research.add_argument("--json", action="store_true")
    research.add_argument("--paired", action="store_true", help="Compare pinned source excerpts and controls")
    history = sub.add_parser("history", help="Exclude Polymarket v2 settlement markers and late observations")
    history.add_argument("file", type=Path, help="One complete v2 token price history response")
    history.add_argument("--start", required=True, type=int, help="Earliest timestamp in epoch seconds")
    history.add_argument("--cutoff", required=True, type=int, help="Information deadline in epoch seconds")
    history.add_argument("--width", required=True, type=int, help="Expected nonzero bucket width in seconds")
    tape = sub.add_parser("tape-audit", help="Separate touches, printed size and displayed queue for one binary book")
    tape.add_argument("file", type=Path, help="Local JSON with a normalized snapshot, clock and trade IDs")
    audit = sub.add_parser("rank-audit", help="Test whether input order determines top-k membership")
    audit.add_argument("file", type=Path, help="CSV with decision,item,score")
    audit.add_argument("--k", required=True, type=int)
    route = sub.add_parser("plan", help="Map a brief to inputs, relevant studies and checks")
    route.add_argument("query")
    route.add_argument("--track", choices=sorted(TRACKS), action="append", default=[])
    route.add_argument("--have", choices=INPUTS, action="append", default=[])
    for cmd in (research, route):
        cmd.add_argument("--limit", type=int, default=5)
    for name, desc in (("barriers", "Bound daily OHLC limits on a JSON ledger"),
                       ("panel", "Evaluate matched probabilistic forecasts from JSON"),
                       ("rules", "Test six fixed spot rules on daily 24/7 close CSV")):
        cmd = sub.add_parser(name, help=desc)
        cmd.add_argument("file", type=Path)
        if name == "rules":
            cmd.add_argument("--start", required=True, help="First return end date, YYYY-MM-DD")
    sub.add_parser("verify", help="Replay stored statistics offline")
    opt = parser.parse_args()
    try:
        result = run(opt)
        if result is not None:
            print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError, csv.Error) as error:
        parser.error(f"Check the {opt.action} input. {error}")


if __name__ == "__main__":
    main()
