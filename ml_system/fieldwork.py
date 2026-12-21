"""Plan and audit private research. Only explicit public searches access external services."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

CHANNELS = {
    "papers": ("Original paper, methods, table, appendix and correction", "ablation limitations replication"),
    "contests": ("Kaggle and other contests, organizer metric and distinct top teams", "top solutions negative results public private split"),
    "code": ("Versioned GitHub or GitLab implementations, issues and tests", "implementation benchmark issue reproduction"),
    "benchmarks": ("Official dataset card, split, license, grader and scoring population", "benchmark evaluation protocol duplicates"),
    "labs": ("Lab posts and technical reports, including unsuccessful runs", "experiments negative results evaluation budget"),
    "docs": ("Official versioned interfaces and data definitions", "documentation schema release notes"),
    "forums": ("Cross Validated, specialist forums and reproductions", "failure leakage alternative explanation"),
    "social": ("X and public practitioner posts with original timestamps", "replication failed baseline"),
    "web": ("General search including Google and domain-specific sources", "counterexample deployment distribution shift"),
    "analogy": ("Another discipline with the same constraint", "dynamics feedback adaptation control invariant"),
}
DATA = {
    "unknown": [
        "Check the project for permitted examples, labels and the evaluator before assuming access.",
        "If missing, identify the smallest representative sample and its availability time.",
    ],
    "missing": [
        "Define outcome, unit, reference population and decision time before sourcing.",
        "Check licensed public benchmarks, partner access and prospective collection. Compare dates and label coverage.",
        "Use synthetic rows for pipeline checks only. Request a small representative real extract for measurement.",
    ],
    "thin": [
        "Count independent units, rare outcomes and support by regime. Plot a learning curve on development groups.",
        "Compare targeted relabeling with an equally sized random sample. Audit a double-labelled subset.",
        "Reserve new sources or later periods for confirmation before collecting additional examples.",
    ],
    "ready": [
        "Check missing outcomes, duplicate and related rows, selection effects, availability and license.",
        "Prioritize gaps with high error contribution. Compare incremental data with a fixed model at matched compute.",
    ],
}
DOMAINS = {
    "general": "Collect a representative reference sample. Check repeated entities, decisions and feedback effects.",
    "series": "Retain release vintages, receipt clocks, calendars, gaps, corrections and entire independent series.",
    "market": "Request ordered quotes, trades, receipt times, outages, fees, acknowledgements and resolution rules. Simulate only.",
    "text": "Audit document versions, labeler disagreements, language, PII and corpus rights. Split by origin.",
    "vision": "Keep scene, subject, device, capture time, annotation policy and rights. Separate near duplicates.",
    "retrieval": "Collect time-stamped queries, eligible candidates, relevance judgments and exposure propensities.",
}
STATUSES = ("primary", "counter", "lead", "blocked", "empty", "excluded")


def checksum(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def plan(topic, data="ready", domain="general", mode="open"):
    topic = " ".join(topic.split())
    if not topic or mode not in ("open", "blind", "offline"):
        raise ValueError("Choose a public topic and a valid research boundary")
    return dict(schema=1, topic=topic, data=data, domain=domain, mode=mode,
                acquisition=[*DATA[data], DOMAINS[domain],
                    "If free options leave a gap, compare a licensed sample against the same control. "
                    "Ask for price, coverage, historical availability, revision policy, retention and training rights. "
                    "Get approval before payment, agreeing to terms or sharing private data."],
                channels={k:dict(scope=description, queries=[f"{topic} {terms}", f"{topic} {domain} failure modes {terms}"]
                                 if mode=="open" else []) for k,(description,terms) in CHANNELS.items()})


def start(folder, spec):
    folder.mkdir(parents=True, mode=0o700, exist_ok=False)
    write(folder/"plan.json", dict(plan=spec, digest=checksum(spec)))
    return spec


def validate(spec, row):
    if row["channel"] not in CHANNELS or row["status"] not in STATUSES or not row["finding"].strip():
        raise ValueError("Unknown channel, status or missing finding")
    if row["status"] in ("primary", "counter", "lead"):
        if spec["mode"] == "blind":
            raise ValueError("Freeze the independent attempt and start a separate permitted research folder")
        u = urlsplit(row["url"])
        if (u.scheme != "https" or not u.hostname or u.username or u.password or
                any(t in u.query.lower() for t in ("token=", "signature=", "key="))):
            raise ValueError("Use a stable public HTTPS reference without credentials")
        if not all(row[k].strip() for k in ("origin", "locator", "limit", "test")):
            raise ValueError("Supply the experiment origin, locator, limit and a discriminating test")
        if row["channel"] in {"social", "forums"} and row["status"] != "lead":
            raise ValueError("Follow the lead to independent evidence in another channel")
    elif any(row.get(k) for k in ("url", "origin", "locator", "test", "limit")):
        raise ValueError("For a gap record only the reason")


def load(folder):
    obj = json.loads((folder/"plan.json").read_text())
    spec = obj["plan"]
    head = checksum(spec)
    if obj["digest"] != head:
        raise ValueError("Plan changed")
    rows = []
    for i, path in enumerate(sorted(folder.glob("source-*.json")), 1):
        entry = json.loads(path.read_text())
        record = entry["record"]
        validate(spec, record)
        if path.name != f"source-{i:05}.json" or entry["previous"] != head or entry["digest"] != checksum([head, record]):
            raise ValueError("Changed or missing source record")
        head = entry["digest"]
        rows.append(record)
    return spec, rows, head


def record(folder, row):
    spec, rows, head = load(folder)
    validate(spec, row)
    if row in rows:
        raise ValueError("Duplicate observation")
    write(folder / f"source-{len(rows)+1:05}.json",
          dict(previous=head, record=row, digest=checksum([head, row])))


def audit(folder, expected=None):
    spec, rows, head = load(folder)
    if expected and head != expected:
        raise ValueError("Research receipt changed")
    primary = [r for r in rows if r["status"] in ("primary","counter")]
    found = {r["channel"] for r in primary}
    sources = {r["origin"].strip().casefold() for r in primary}
    missing = sorted(set(CHANNELS) - {r["channel"] for r in rows})
    groups = {c: sorted({r["status"] for r in rows if r["channel"]==c}) for c in CHANNELS}
    checks = dict(open_review=spec["mode"]=="open", all_channels_addressed=not missing,
                  distinct_origins=len(sources)>=2, independent_links=len({r["url"].split("#")[0] for r in primary})>=2,
                  counterexample=any(r["status"]=="counter" for r in primary),
                  method_evidence=bool(found & {"papers", "code", "contests", "labs"}),
                  evaluation_evidence=bool(found & {"docs","benchmarks"}))
    return dict(digest=head, mode=spec["mode"], records=len(rows), coverage=groups, unvisited=missing,
                gaps=[dict(channel=r["channel"], reason=r["finding"]) for r in rows
                      if r["status"] in ("blocked", "empty", "excluded")],
                declared_primary_origins=len(sources), checks=checks,
                ready_for_review=all(checks.values()),
                note="Structural checks only. A reader must verify independence, claims, coverage and transfer.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="action", required=True)
    s = cli.add_parser("start", help="Use general terms only. Keep the output private.")
    s.add_argument("topic")
    s.add_argument("folder", type=Path)
    s.add_argument("--data", choices=DATA, default="ready")
    s.add_argument("--domain", choices=DOMAINS, default="general")
    s.add_argument("--mode", choices=["open", "blind", "offline"], default="open")
    r = cli.add_parser("record")
    r.add_argument("folder", type=Path)
    r.add_argument("channel", choices=CHANNELS)
    r.add_argument("status", choices=STATUSES)
    r.add_argument("finding")
    for field in ("url", "origin", "locator", "limit", "test"):
        r.add_argument("--"+field, default="")
    a = cli.add_parser("audit")
    a.add_argument("folder", type=Path)
    a.add_argument("--expect")
    from . import claims, explore, gather, passages
    explore.register(cli)
    gather.register(cli)
    passages.register(cli)
    claims.register(cli, r)
    args = parser.parse_args()
    try:
        if args.action == "weigh":
            result = claims.weigh(args)
        elif args.action == "inspect":
            result = passages.run(args)
        elif args.action == "gather":
            result = gather.run(args)
        elif args.action == "explore":
            result = explore.run(args)
        elif args.action == "start":
            result = start(args.folder, plan(args.topic, args.data, args.domain, args.mode))
        else:
            if args.action == "record":
                claims.add(args)
            result = audit(args.folder, getattr(args, "expect", None))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if args.action in ("audit", "record"):
        from .studio.session import publish as show
        show(records=result["records"], receipt=result["digest"])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
