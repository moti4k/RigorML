"""An offline graph of mechanism tests. Holdout results are history, never automatic promotion."""

from collections import defaultdict
import json
from pathlib import Path
import math
import statistics

from .seal import sha

PANEL = Path(__file__).resolve().parents[2] / "benchmarks" / "system" / "auto"


def observations(panel):
    pilot = json.loads((panel / "discovery.json").read_bytes())
    transfer = json.loads((panel / "transfer.json").read_bytes())
    for r in pilot["rows"]:
        yield "discovery", r["family"], r["metric"], r["formula"], r["scores"], r["receipt"]
    for r in transfer["results"]:
        yield "transfer", r["name"], r["metric"], r, r["individual"], r["receipt"]


def graph(metric=None, exclude=(), panel=PANEL):
    from . import mechanisms

    excluded = {s.casefold() for s in exclude}
    nodes = {}
    links = []
    comparisons = defaultdict(list)
    seen = set()

    def node(key, kind, **props):
        nodes[key] = dict(id=key, kind=kind, **props)
        return key

    def connect(a, b, relation, **props):
        links.append(dict(source=a, target=b, relation=relation, **props))

    for study, family, measure, f, scores, receipt in observations(panel):
        if family.casefold() in excluded or (metric and metric != measure):
            continue
        if receipt in seen:
            raise ValueError("Duplicate run in the evidence graph")
        seen.add(receipt)
        op, gate = f["primitive"], f["normalizer"]
        key = f"{op}/{gate}"
        if key not in nodes:
            node(
                key,
                "composition",
                formula=f"({mechanisms.OPS[op][0]}) * {mechanisms.GAINS[gate][0]}",
                applies="Two varying numeric measurements with fit-only scaling",
                risk="A selected coordinate may be unstable across samples. Check units and temporal order.",
                cost="One extra input after two ablations, fit-time screening of at most 12 coordinates",
            )
            for kind, name, ops, ref in (
                ("symmetry", op, mechanisms.OPS, "symmetry"),
                ("normalizer", gate, mechanisms.GAINS, "gain control"),
            ):
                elementary = kind + "/" + name
                if elementary not in nodes:
                    node(elementary, kind, formula=ops[name][0], risk=ops[name][1])
                    url = mechanisms.REFERENCES[ref]
                    connect(elementary, node(url, "reference"), "inspired_by")
                connect(key, elementary, "requires")
            connect(
                key,
                node(
                    "separate",
                    "ablation",
                    test="Same two features and linear estimator, omit their product",
                ),
                "compare_against",
            )
        population = node(study + "/" + family, "task", family=family, panel=study, metric=measure)
        test = node(
            receipt,
            "experiment",
            columns=f["operands"],
            control=scores["separate"],
            candidate=scores["joint"],
            split="audit",
            status="historical diagnostic",
        )
        connect(test, population, "evaluated_on")
        connect(test, key, "tested")
        delta = scores["separate"] - scores["joint"]
        if not math.isfinite(delta):
            raise ValueError("Invalid measured change")
        comparisons[key, population].append(delta)
    for (key, pop), values in sorted(comparisons.items()):
        avg = statistics.mean(values)
        relation = "lower_loss" if avg > 1e-10 else "higher_loss" if avg < -1e-10 else "unchanged"
        connect(
            key,
            pop,
            relation,
            delta=avg,
            observations=len(values),
            consistent=all(
                abs(v) <= 1e-10 if relation == "unchanged" else v * avg > 0 for v in values
            ),
        )
    return dict(
        schema=1,
        nodes=list(nodes.values()),
        edges=links,
        counts=dict(
            runs=len(seen),
            families=sum(n["kind"] == "task" for n in nodes.values()),
            contrasts=len(comparisons),
        ),
        reports={f: sha(panel / f) for f in ("discovery.json", "transfer.json")},
        scope="One direction per composition and task. Operands may vary. Cross-task evidence is observational. Exclude all task aliases before reading. Never use for blind evaluations.",
    )


def implementation(exclude=(), panel=PANEL):
    """Trace implementation leads separately from measurements on new populations."""
    from hashlib import sha256
    from .seal import encode

    base = panel / "acquisition"
    reports, nodes, edges = {}, {}, []
    skip = {item.casefold() for item in exclude}

    def report(name):
        path = base / name
        raw = path.read_bytes()
        reports[name] = sha256(raw).hexdigest()
        doc = json.loads(raw)
        if "panel" in doc:
            payload = dict(source=doc["source"], files=doc["files"])
            if sha256(encode(payload)).hexdigest() != doc["panel"]:
                raise ValueError("Invalid acquisition receipt")
        return doc

    def add(key, kind, **props):
        nodes[key] = dict(id=key, kind=kind, **props)
        return key

    def link(a, b, relation, **props):
        edges.append(dict(source=a, target=b, relation=relation, **props))

    if not skip.intersection({"m5", "m5-forecasting-accuracy", "m5-methods"}):
        data = report("m5.json")
        for f in data["files"]:
            src = add(
                f["sha256"],
                "implementation",
                contest=data["contest"],
                url=f["source"],
                rank=f["rank"],
                provenance=f["rank_source"],
                unparsed=f["unparsed"],
            )
            for c in f["candidates"]:
                dest = add(c["mechanism"], "clue", test=c["test"])
                link(
                    src,
                    dest,
                    "static_clue",
                    description=f["description"],
                    comparison=c["comparison"],
                    sites=c["sites"],
                )

        if not skip.intersection({"bike", "bike-sharing", "bike-sharing-dataset", "uci-275"}):
            bike = report("transfer.json")
            if bike["source"]["inventory"] != reports["m5.json"]:
                raise ValueError("Implementation inventory changed")
            key = add(
                "seasonal-transport",
                "hypothesis",
                command="auto seasonal",
                assumption="Nonnegative counts observed on a regular seasonal grid",
                control="Seasonal median and lagged residual without rescaling",
            )
            link(key, "lagged-window", "inspired_by")
            for phase, d in bike["results"].items():
                task = add(
                    "bike/" + phase,
                    "task",
                    family="bike",
                    period=phase,
                    metric="rmse",
                    receipt=bike["panel"],
                )
                link(
                    key,
                    task,
                    "measured",
                    control=d["rmse"]["ab"],
                    candidate=d["rmse"]["abc"],
                    **d["transport"],
                )
                link(
                    add(
                        "past-weather",
                        "hypothesis",
                        control="Availability only above the lagged residual model",
                    ),
                    task,
                    "measured",
                    control=d["rmse"]["mask"],
                    candidate=d["rmse"]["weather"],
                    **d["weather"],
                )

    hidden = {
        "air": {"air", "beijing", "uci-501"},
        "risk": {"risk", "btc", "eth", "coinmetrics", "coin-metrics"},
    }
    allowed = {k for k, v in hidden.items() if not skip.intersection(v)}
    if allowed:
        runs = report("results.json")
        for label, d in runs["results"].items():
            family, phase = label.split("_")
            if family not in allowed:
                continue
            task = add(
                label, "task", family=family, period=phase, metric="rmse", receipt=runs["panel"]
            )
            key = add("peer", "hypothesis", control="Availability without the peer measurement")
            s = d["scores"]
            link(
                key,
                task,
                "measured",
                control=s["mask"],
                candidate=s["peer"],
                delayed=s["delayed"],
                **d["primary"],
            )
    return dict(
        schema=1,
        nodes=list(nodes.values()),
        edges=edges,
        reports=reports,
        scope="Historical development only. No blind use. Code clues are not effects. Positive gain means lower RMSE within the named population.",
    )


def bind(cmds):
    t = cmds.add_parser(
        "graph", help="Trace measured compositions to sources, controls and failures"
    )
    t.add_argument(
        "--implementation",
        action="store_true",
        help="Trace code clues to separate, matched experiments",
    )
    t.add_argument("--exclude", action="append", default=[])
    t.add_argument(
        "--sources",
        action="store_true",
        help="Trace method provenance, requirements and measured regressions",
    )
    t.add_argument("--id", action="append", default=[], help="Inspect individual source cards")
    mode = t.add_mutually_exclusive_group()
    mode.add_argument(
        "--expanded",
        action="store_true",
        help="Export linked papers, solution steps, notebook sites and measured comparisons",
    )
    mode.add_argument(
        "--stats", action="store_true", help="Count evidence by kind in the expanded graph"
    )
    mode.add_argument(
        "--html", type=Path, help="Write an offline interactive graph to a new HTML file"
    )
    mode.add_argument("--find", help="Question in English or Russian for a local evidence review")
    mode.add_argument("--topic", help="Inspect a single topic from --stats")
    t.add_argument(
        "--semantic",
        action="store_true",
        help="Also trace latent method matches and solution neighbors for --find",
    )
    t.add_argument(
        "--limit", type=int, help="Maximum routes and reading leads for --find or --topic"
    )
    t.add_argument(
        "--split",
        choices=("grouped", "ordered"),
        help="Filter development recipe contrasts in --find or --topic",
    )
    t.add_argument("--metric", choices=("log_loss", "rmse"))


def main(a):
    search = a.find is not None or a.topic is not None
    if a.split and not search:
        raise ValueError("Use --split with --find or --topic")
    if a.semantic and a.find is None:
        raise ValueError("Use --semantic with --find")
    if a.limit is not None and not search:
        raise ValueError("Use --limit with --find or --topic")
    if a.stats or a.expanded or a.html or search:
        if a.implementation or a.sources or a.id or (a.metric and not search):
            raise ValueError("Choose only one type of graph")
        from . import connections, evidence_routes
        from ..studio.session import publish

        if search:
            output = evidence_routes.find(
                a.find,
                topic=a.topic,
                split=a.split,
                metric=a.metric,
                exclude=a.exclude,
                semantic=a.semantic,
                limit=3 if a.limit is None else a.limit,
            )
            publish(routes=len(output["routes"]),
                    readings=sum(len(r["papers_and_proposed_tests"]) for r in output["routes"]),
                    tests=sum(len(r["proposals_from_ranked_steps"]) for r in output["routes"]))
        else:
            output = connections.graph(a.exclude)
            publish(nodes=output["counts"]["nodes"], links=output["counts"]["edges"])
            if a.html:
                connections.render(output, a.html)
                print(a.html)
                return
            if a.stats:
                output["topics"] = [
                    node["id"].split("/", 1)[1]
                    for node in output.pop("nodes")
                    if node["kind"] == "topic"
                ]
                del output["edges"], output["pins"]
    elif a.implementation:
        if a.sources or a.id or a.metric:
            raise ValueError("Use --implementation with optional --exclude only")
        output = implementation(a.exclude)
    elif a.sources or a.id:
        if a.metric:
            raise ValueError("Metric filtering applies to the composition graph only")
        from .trace import graph as provenance

        output = provenance(a.exclude, a.id)
    else:
        output = graph(a.metric, a.exclude)
    print(json.dumps(output, indent=2, allow_nan=False, ensure_ascii=False))
