"""Keep an independent plan, read sources, then prioritize falsifiable tests."""
import argparse
import csv
import json
from pathlib import Path

from .idea_memory import ledger, verdict


def load(path):
    if path:
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def render(p):
    if "brief" not in p:
        return json.dumps(p, ensure_ascii=False, indent=2, allow_nan=False)
    lines = [p["instruction"]]
    if "items" in p:
        n = p["counts"]
        lines.append(f'{n["eligible"]:,} records · {n["methods"]:,} method labels · {n["matched"]:,} matches')
    if p.get("analogies"):
        lines.append("Adapt the target before using · "+", ".join(r["method"] for r in p["analogies"]))
    for i, row in enumerate(p.get("items", []), 1):
        info = f' · {row["score"]:.3f} · position {row["position"]}' if "score" in row else ""
        lines.extend(["", f'{i:2}. {row["method"]} · {row["kind"]}{info}',
                      "    "+row["title"], "    "+row["text"]])
        if row.get("test"):
            lines.append("    Test · "+row["test"])
        if row.get("verify"):
            lines.append("    Verify first · "+", ".join(row["verify"]))
        if row.get("outcomes"):
            lines.append("    Reported · "+json.dumps(row["outcomes"]))
        if row.get("risk"):
            lines.append("    Risk · "+row["risk"])
        if row.get("local"):
            s = row["local"]
            lines.append(f'    History · {s["wins"]} positive, {s["neutral"]} uncertain, {s["losses"]} negative')
        if row.get("source"):
            lines.extend(["    "+row["scope"], "    "+row["source"]])
    return "\n".join(lines)


def command(args):
    a = args.action
    if a == "compare":
        from .idea_challenge import compare
        with args.oof.open(encoding="utf-8", newline="") as file:
            table = csv.DictReader(file)
            if table.fieldnames != ["unit", "fold", "label", "original", "proposal"]:
                raise ValueError("Expected columns unit,fold,label,original,proposal")
            rows = list(table)
            if not rows or any(None in r or any(not v or v != v.strip() for v in r.values()) for r in rows):
                raise ValueError("Missing or malformed out-of-fold predictions")
        result = compare(*([r[k] for r in rows] for k in table.fieldnames), margin=args.margin)
        if args.memory:
            from .idea_memory import fingerprint
            if not all([args.independent_rows, args.family, args.method, args.context]):
                raise ValueError("To learn supply --independent-rows, --family, --method and --context")
            ctx = load(args.context)
            if (not isinstance(ctx, dict) or set(ctx) != {"domain", "metric", "direction", "baseline", "traits"}
                    or ctx["metric"] != "balanced_accuracy" or ctx["direction"] != "max"):
                raise ValueError("Automatic learning requires a balanced_accuracy maximization contract")
            trial = dict(ctx, **{k: result[k] for k in ("control", "candidate", "half_width", "margin", "split_sha256")},
                         method=args.method, family=args.family, panel="paired-development",
                         report="oof:"+fingerprint(sorted(rows, key=lambda row: row["unit"])))
            _, head = ledger(args.memory, append=[trial], expected=args.expect)
            result.update(memory_head=head, movement={-1:"down", 0:"hold", 1:"up"}[verdict(trial)])
        elif any([args.context, args.method, args.family, args.expect]):
            raise ValueError("Provide --memory to learn from this comparison")
        return result
    if a in ("record", "audit"):
        rows = []
        if a == "record":
            data = load(args.file)
            rows = data if isinstance(data, list) else [data]
            if not rows:
                raise ValueError("Empty comparison file")
        saved, head = ledger(args.memory, append=rows, expected=args.expect)
        return dict(head=head, total=len(saved), appended=len(rows),
                    decisions=[dict(method=r["method"], movement={-1:"down", 0:"hold", 1:"up"}[verdict(r)]) for r in rows])
    from .idea_queue import queue
    if a == "fresh":
        return queue(args.brief, mode=a)
    if a == "reference":
        from .idea_portfolio import recommend
        return dict(order=recommend(load(args.profile), exclude=args.exclude),
                    scope="Numeric IID classification only. Use this order to propose a test.")
    history, head, context = [], None, None
    if getattr(args, "memory", None):
        if not args.context:
            raise ValueError("A task context is required for history")
        context = load(args.context)
        history, head = ledger(args.memory, expected=args.expect)
    elif getattr(args, "expect", None) or getattr(args, "context", None):
        raise ValueError("Provide --memory for local feedback")
    packet = queue(args.brief, mode="all" if getattr(args, "all_records", False) else a,
                   target=args.target, limit=args.limit, query=context, history=history,
                   proposals=load(getattr(args, "proposals", None)), exclude=args.exclude,
                   available=args.available, missing=args.missing, reputation=not getattr(args, "no_prior", False))
    if head is not None:
        packet["memory_head"] = head
    return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="python -m rigorml ideas")
    actions = parser.add_subparsers(dest="action", required=True)
    for act, help_text in [
        ("fresh", "Start independently, without a catalogue or history"),
        ("evidence", "Read unranked observations without proposed tests or author ratings"),
        ("rank", "Prioritize a diverse queue with optional proposals and scoped feedback"),
        ("record", "Append measured paired development comparisons"),
        ("audit", "Verify a local comparison chain against a saved head"),
        ("compare", "Challenge a classifier on aligned development predictions"),
        ("reference", "Replay the small numeric classification portfolio")
    ]:
        p = actions.add_parser(act, help=help_text)
        if act in ("fresh", "rank", "evidence"):
            p.add_argument("brief")
            p.add_argument("--json", action="store_true", help="Machine-readable UTF-8 packet")
        if act in ("rank", "evidence", "reference"):
            p.add_argument("--exclude", action="append", default=[], help="Hide lineage by contest slug or source identifier")
        if act in ("rank", "evidence"):
            p.add_argument("--available", action="append", default=[])
            p.add_argument("--missing", action="append", default=[])
            p.add_argument("--limit", type=int, default=8)
            p.add_argument("--target", choices=["auto", "continuous", "any"], default="auto",
                           help="Separate classification-only analogies from continuous target candidates")
        if act in ("rank", "record", "audit", "compare"):
            p.add_argument("--memory", type=Path, required=act in ("audit", "record"), help="Private JSONL file")
            p.add_argument("--expect", help="Last independently saved history SHA256")
        if act == "rank":
            p.add_argument("--proposals", type=Path, help="Local JSON array of original ideas")
            p.add_argument("--context", type=Path, help="Local task contract and normalized descriptors")
            p.add_argument("--no-prior", action="store_true", help="Disable placement and author bonuses")
            p.add_argument("--all-records", action="store_true", help="Use score order without diversity slots")
        if act == "reference":
            p.add_argument("profile", type=Path, help="An entry in benchmarks/system/priority/profiles.json")
        if act == "record":
            p.add_argument("file", type=Path, help="One comparison or a JSON array")
        if act == "compare":
            p.add_argument("oof", type=Path, help="CSV with unit,fold,label,original,proposal")
            p.add_argument("--margin", type=float, default=.005)
            p.add_argument("--independent-rows", action="store_true", help="Confirm independent development units")
            p.add_argument("--context", type=Path)
            p.add_argument("--method", help="Exact method key in the queue")
            p.add_argument("--family", help="Stable task family across related datasets")
    args = parser.parse_args()
    try:
        packet = command(args)
        body = json.dumps(packet, ensure_ascii=False, indent=2, allow_nan=False) if getattr(args, "json", False) else render(packet)
        print(body)
    except (ValueError, KeyError, TypeError, OSError, csv.Error, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
