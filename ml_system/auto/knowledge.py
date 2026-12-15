"""An offline graph of mechanism tests. Holdout results are history, never automatic promotion."""

from collections import defaultdict
import json
from pathlib import Path
import math
import statistics

from . import mechanisms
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
            consistent=all(abs(v) <= 1e-10 if relation == "unchanged" else v * avg > 0 for v in values),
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


def bind(cmds):
    t = cmds.add_parser("graph", help="Trace measured compositions to sources, controls and failures")
    t.add_argument("--exclude", action="append", default=[])
    t.add_argument(
        "--sources",
        action="store_true",
        help="Trace method provenance, requirements and measured regressions",
    )
    t.add_argument("--id", action="append", default=[], help="Inspect individual source cards")
    t.add_argument("--metric", choices=("log_loss", "rmse"))


def main(a):
    if a.sources or a.id:
        if a.metric:
            raise ValueError("Metric filtering applies to the composition graph only")
        from .trace import graph as provenance

        output = provenance(a.exclude, a.id)
    else:
        output = graph(a.metric, a.exclude)
    print(json.dumps(output, indent=2, allow_nan=False))
