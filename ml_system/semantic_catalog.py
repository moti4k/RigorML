"""Resolve evidence and remove restricted lineages before fitting either search index."""

import csv
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import re
from urllib.parse import unquote, urlsplit

from .campaign.ideas import CATALOG, load_catalog


# Extra panels mentioned in scopes and transfer reports outside the competition graphs.
_PANELS = {
    "calendar-release-join": "bike-sharing-demand",
    "hour-by-workingday-profile": "bike-sharing-demand i94 seoul-bike-sharing",
    "held-repository-agent-evaluation": "gemma-4-developer-agent-competition",
    "brightness-normalized-foreground-shape": "cdnet",
    "symmetric-position-pooling": "deepchrome e047",
    "retrieved-hard-negatives": "beir scifact fiqa",
    "train-only-privileged-targets": "kneemri",
    "group-convolution-versus-augmentation": "cifar-10",
    "deterministic-capped-text-vocabulary": "nlp-getting-started spam sentiment",
    "fixed-depth-sparse-dense-fusion": "beir scifact fiqa arguana",
    "label-conditional-row-likelihood": "bank-marketing magic credit-g",
    "aligned-oof-logit-stacking": "electricity phoneme bank-marketing",
    "nested-aggregation-selection": "magic spambase electricity occupancy",
    "nonnegative-logit-stacking": "occupancy appliances beijing shoppers",
    "shared-vs-independent-forest-partitions": "energy-efficiency",
    "matched-slate-ranking-for-observable-candidates": "scifact seoul-bike-sharing",
}
_FAMILIES = (
    "wunder wunderfund wundernn connectome wunderfund-rnn-challenge alpha-connectome alfa-connectome",
    "binance binance-futures btcusdt ethusdt binance-future-orderbook",
    "polymarket polymarket-users",
    "coinmetrics coinmetrics-weekly btc eth doge xrp ltc",
    "m5 m5-forecasting-accuracy m5-forecasting-uncertainty",
    "m4 m4-forecasting",
    "airline-s6e10 playground-series-s6e10",
    "pizza random-acts-of-pizza",
    "nomad nomad2018 nomad2018-predict-transparent-conductors",
    "eedi eedi-mining-misconceptions-in-mathematics",
    "optiver optiver-trading-at-the-close optiver-realized-volatility-prediction",
    "rsna rsna-knee-abnormality-detection",
    "nfl nfl-player-contact-detection",
    "arc-agi-2 arc-prize-2026-arc-agi-2",
    "cifar10 cifar-10",
    "insults detecting-insults-in-social-commentary",
    "cactus aerial-cactus-identification",
    "otto otto-recommender-system",
    "bike-sharing-demand uci-bike-sharing capital-bikeshare uci-275 long275",
    "uci-560 long560 seoul-bike-sharing seoul-bike-sharing-demand",
    "uci-374 long374 appliances appliances-energy-prediction",
    "uci-222 bank-marketing frequent",
    "nlp-getting-started disaster-tweets",
    "magic magic-telescope",
    "leaf leaf-classification",
    "spooky spooky-author-identification",
)


def _key(value):
    """Treat URL fragments, arXiv versions and raw/blob mirrors as the same source."""
    path = unquote(value).lower().strip()
    if "://" in path:
        parts = urlsplit(path)
        path = (parts.hostname or "").removeprefix("www.") + parts.path
        path = path.removeprefix("dx.doi.org/").removeprefix("doi.org/")
        path = path.replace("raw.githubusercontent.com/", "github.com/").replace("/blob/", "/")
        paper = re.match(r"(?:export\.)?arxiv.org/(?:abs|pdf|html)/(\d+\.\d+)", path)
        if paper:
            return "arxiv-" + paper[1]
    return re.sub(r"[\W_]+", "-", path).strip("-")


def exclusion_keys(exclude):
    values = (exclude,) if isinstance(exclude, str) else tuple(exclude)
    keys = {_key(value) for value in values}
    for value in values:
        uci = re.search(r"archive\.ics\.uci\.edu/(?:dataset|static/public)/(\d+)(?:/|$)", value, re.I)
        if uci:
            keys.add("uci-" + uci[1])
        match = re.search(r"kaggle\.com/(?:c|competitions)/([^/?#]+)", value, re.I)
        if match:
            keys.discard(_key(value))
            keys.add(_key(match[1]))
        if value.lower().startswith(("kaggle:", "mle-bench:", "sha256:", "doi:")):
            keys.add(_key(value.split(":", 1)[1]))
    for family in _FAMILIES:
        names = set(family.split())
        if keys & names:
            keys.update(names)
    return tuple(sorted(keys - {""}))


def _reference(entry):
    node = entry.get("node", entry)
    link = node.get("evidence") or node.get("url") or node["path"]
    identities = [link]
    for name in ("source_sha256", "snapshot_sha256", "normalized_text_sha256", "sha256", "snapshot_url"):
        if node.get(name):
            identities.append(node[name])
    if node.get("doi"):
        identities.append(node["doi"])
    if node.get("id") and "evidence" not in node:
        identities.append("paper:" + node["id"])
    return tuple(identities)


def _record(key, method, title, mechanism, experiment, terms, scope, sources, refs,
            requires=(), conflicts=(), steps=(), parent=None, decision=None):
    return dict(id=key, method=method, title=title, mechanism=mechanism, experiment=experiment,
                terms=terms, scope=scope, source=refs[0][0], provenance=sorted(set(sources)),
                references=refs, requires=list(requires), conflicts=list(conflicts),
                steps=list(steps), parent=parent, decision=decision)


@lru_cache(maxsize=1)
def _catalog():
    cards, _ = load_catalog()
    directory = CATALOG.parent
    graph_files = json.loads(CATALOG.read_bytes())["graph_files"]
    methods = defaultdict(list)
    predecessors = {}
    aliases = {}
    primary = defaultdict(set)
    for filename in graph_files:
        for graph in json.loads((directory / filename).read_bytes()):
            slug = graph["slug"]
            aliases[graph["case"]] = slug
            nodes = {node["id"]: node for node in graph["nodes"]}
            for node in nodes.values():
                primary[slug].update(_reference(node))
                primary[slug].add(graph["rank_evidence"])
                before = [nodes[step]["method"] for step in node["requires"]]
                predecessors[slug, graph["rank"], node["id"]] = before
                key = node["stage"] + ":" + node["method"]
                methods[key].append((slug, node, before))

    rows = []
    for card in cards:
        key = card["id"]
        refs = [_reference(entry) for entry in card["evidence"]]
        if "transfer_report" in card:
            path = (directory / card["transfer_report"]).resolve()
            refs.append((str(path.relative_to(directory.parents[1])), sha256(path.read_bytes()).hexdigest()))
        steps = [step for entry in card["evidence"] if "node" in entry
                 for step in predecessors[entry["competition"], entry["rank"], entry["node"]["id"]]]
        sources = card["competitions"] + _PANELS.get(key, "").split()
        rows.append(_record("idea:" + key, key, card["title"], card["mechanism"], card["experiment"],
                            card["keywords"], card["scope"], sources, refs, card["requires"],
                            card["conflicts"], steps))

    with (directory / "method-guides.tsv").open(encoding="utf-8") as file:
        guides = {row["id"]: row for row in csv.DictReader(file, delimiter="\t")}
    for key, anchors in sorted(methods.items()):
        guide = guides[key]
        slug, node, steps = anchors[0]
        # A shared guide can have several origins. Drop the whole guide if any is held out.
        rows.append(_record(key, node["method"], node["method"].replace("-", " "), guide["benefit"],
                            guide["usage"] + ". " + guide["validation"] + ".", node["label"] + " " + guide["when"],
                            guide["when"] + ". A ranked example does not establish an effect.",
                            [s for s, _, _ in anchors], [_reference(n) for _, n, _ in anchors],
                            steps=steps))

    for cycle in (75, 79, 83):
        path = directory / f"reports/context-c{cycle}.json"
        for trial in json.loads(path.read_bytes())["trials"]:
            # The task files and source manifests describe inputs. Cite the measured results.
            evidence = [e for e in trial["evidence"] if "results" in e["path"] or "/reports/" in e["path"]]
            for artifact in evidence:
                path = directory.parents[1] / artifact["path"]
                if sha256(path.read_bytes()).hexdigest() != artifact["sha256"]:
                    raise ValueError(f"Trial evidence has changed for {trial['id']}")
            refs = [_reference(e) for e in evidence + trial.get("references", [])]
            for source in trial["sources"]:
                primary[source].update(refs[0])
            parent = trial["topic"] if trial["topic"].startswith("idea:") else None
            comparison = f"{trial['candidate']} against {trial['control']}"
            experiment = f"Compare {comparison} on paired splits using {trial['metric']}."
            rows.append(_record("trial:" + trial["id"], trial["id"], comparison, trial["mechanism"],
                                experiment, trial["terms"], trial["scope"], trial["sources"], refs,
                                trial["requires"], trial.get("conflicts", []), parent=parent,
                                decision=trial["decision"]))
    for card in json.loads((directory.parent / "system/lab-transfers.json").read_bytes()):
        refs = [(card["source"], card["source_sha256"]), (card["paper"],), (card["evidence"],)]
        for ref in refs:
            primary[card["contest"]].update(ref)
        record = _record("transfer:"+card["id"], card["method"], card["title"], card["mechanism"],
                         card["experiment"], " ".join(card["terms"]), card["scope"]+" "+card["failure"],
                         [card["contest"]], refs, requires=card["requires"], steps=card["stages"][:-1])
        record.update(stages=card["stages"], evidence_type="reviewed_code", rank=card["rank"])
        rows.append(record)
    from .observations import extend
    for extra in extend(_record):
        for family in extra["provenance"]:
            for ref in extra["references"]:
                primary[family].update(ref)
        rows.append(extra)
    for row in rows:
        row["sources"] = list(dict.fromkeys(ref[0] for ref in row["references"]))
    return rows, aliases, primary


def allowed_rows(keys=()):
    """Suppress source copies and downstream derivatives before computing any corpus statistics."""
    rows, aliases, primary = _catalog()
    if not keys:
        return rows
    blocked = set(keys)
    blocked.update(_key(slug) for alias, slug in aliases.items() if _key(alias) in blocked)
    # First associate physical copies of one publication or file. Avoid connecting two
    # independent papers just because a synthesis cites both.
    references = [set(map(_key, ref)) for row in rows for ref in row["references"]]
    for source, files in primary.items():
        if _key(source) in blocked:
            blocked.update(map(_key, files))
    previous = -1
    while previous != len(blocked):
        previous = len(blocked)
        for ref in references:
            if blocked & ref:
                blocked.update(ref)

    removed, copies = set(), set()
    for row in rows:
        names = [row["id"], row["method"], *row["provenance"]]
        names.extend(name for ref in row["references"] for name in ref)
        if blocked.intersection(map(_key, names)):
            removed.add(row["id"])
            copies.add(_key(row["mechanism"]))
    # The same abstract can be attached to a second study. A withheld derivative
    # can itself have both copies and children.
    previous = -1
    while previous != len(removed):
        previous = len(removed)
        for row in rows:
            if row["parent"] in removed or _key(row["mechanism"]) in copies:
                removed.add(row["id"])
                copies.add(_key(row["mechanism"]))
    return [row for row in rows if row["id"] not in removed]
