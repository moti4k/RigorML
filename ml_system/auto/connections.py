"""Join evidence by source, pipeline step, or explicit test. Never infer effects from edge counts."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

from ..campaign.ideas import CATALOG, load_catalog
from ..campaign import effects
from ..semantic_catalog import exclusion_keys, _key
from . import frontier, seal, trace

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "benchmarks/system/auto/connections"
STUDY = DATA.parent / "shortlist"
NEURIPS = "https://papers.nips.cc/paper_files/paper/"
BASIS_PAPER = "reading/neurips-9e9f0ffc3d836836ca96cbf8fe14b105"
ARMS = {
    "linear": "Ridge (alpha 4) or logistic regression (C 0.3)",
    "degree2": "Linear control with degree-two polynomial expansion",
    "local": "Distance-weighted nearest neighbors, at most 15",
    "hist": "Histogram boosting, 120 iterations, 24 leaves, L2 0.1",
    "shallow": "Histogram boosting, 120 iterations, 5 leaves, L2 4",
    "extra": "128 extremely randomized trees, min leaf size 3",
    "radial": "Linear control on 384 random Fourier features",
    "hinges": "Linear control plus positive parts at fit quintiles",
    "steps": "Linear control plus threshold indicators at fit quintiles",
    "zero": "Linear control plus as many zero columns as hinges",
}
POLICY = (
    "Historical development only. Evaluate each candidate on fresh units. "
    "Titles suggest reading, code sites show static dependencies, ranks apply to whole solutions. "
    "A positive delta favors the candidate within the stated comparison. "
    "Never use this graph for a blind attempt."
)


def load(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def verify():
    pins = load(DATA / "pins.json")
    for rel, expected in pins.items():
        path = (ROOT / rel).resolve()
        if not path.is_relative_to(ROOT) or seal.sha(path) != expected:
            raise ValueError(f"Changed graph input: {rel}")
    return pins


class Network:
    def __init__(self, exclude=()):
        self.pins = verify()
        self.skip = set(exclusion_keys(exclude))
        if exclude and not self.skip:
            raise ValueError("Supply a named source to exclude")
        base = trace.graph(exclude)
        self.nodes = {n["id"]: n for n in base["nodes"]}
        self.edges = base["edges"]
        self.coverage = {}
        self.topics = load(DATA / "topics.json")

    def add(self, key, kind, **attrs):
        row = dict(id=key, kind=kind, **attrs)
        if self.nodes.setdefault(key, row) != row:
            raise ValueError(f"Conflicting graph id {key}")
        return key

    def link(self, source, target, relation, **attrs):
        self.edges.append(dict(source=source, target=target, relation=relation, **attrs))

    def paper_cards(self):
        for entry in load(DATA / "briefs.json"):
            ident = entry.pop("id")
            topic = entry.pop("topic")
            if self.skip.intersection(
                map(
                    _key,
                    [
                        ident,
                        "reading/" + ident,
                        entry["url"],
                        entry["title"],
                        entry["abstract_sha256"],
                        ident.split("-", 1)[1],
                    ],
                )
            ):
                continue
            key = self.add("reading/" + ident, "abstract", **entry)
            self.link("topic/" + topic, key, "motivated_by")
            self.link(
                key,
                self.add("source/" + entry["url"], "source", location=entry["url"]),
                "documented_by",
                locator="Abstract",
                local_match=False,
            )

    def pipelines(self):
        for name in load(CATALOG)["graph_files"]:
            path = CATALOG.parent / name
            if str(path.relative_to(ROOT)) not in self.pins:
                raise ValueError("Unregistered solution file")
            for g in load(path):
                # If any step is excluded, never present the remaining steps as a complete solution.
                steps = {v["id"]: v["stage"] + ":" + v["method"] for v in g["nodes"]}
                if not set(steps.values()) <= self.nodes.keys():
                    continue
                prefix = "solution/" + g["slug"] + "/" + str(g["rank"])
                team = self.add(
                    prefix,
                    "ranked_solution",
                    contest=g["slug"],
                    rank=g["rank"],
                    team=g["team"],
                    rank_evidence=g["rank_evidence"],
                )
                for step in g["nodes"]:
                    method = steps[step["id"]]
                    anchor = prefix + "/" + step["id"]
                    site = {
                        k: v
                        for k, v in step.items()
                        if k not in ("id", "requires", "stage", "method")
                    }
                    self.add(anchor, "solution_step", **site)
                    self.link(team, anchor, "includes")
                    self.link(anchor, method, "uses_method")
                    for parent in step["requires"]:
                        self.link(prefix + "/" + parent, anchor, "feeds")

        cards, _ = load_catalog()
        for card in cards:
            source = "idea:" + card["id"]
            if source not in self.nodes:
                continue
            for ref in card["evidence"]:
                if "node" in ref:
                    step = f"solution/{ref['competition']}/{ref['rank']}/{ref['node']['id']}"
                    if step in self.nodes:
                        self.link(source, step, "draws_on_step")
        for claim in effects.checked_effects():
            ident = (
                "claim:report-"
                + sha256(json.dumps(claim, sort_keys=True).encode()).hexdigest()[:16]
            )
            if ident in self.nodes:
                method = self.add("reported/" + claim["method"], "report_label")
                self.link(
                    method, ident, "author_reports", rank=claim["rank"], outcomes=claim["outcomes"]
                )

    def pairs(self):
        """Use two actual steps as prompts for a new experiment, never as a head-to-head result."""
        for case in load(DATA / "pairs.json"):
            contest = case["contest"]
            topic = case["topic"]
            a, b = case["steps"]
            if a.split("/")[0] == b.split("/")[0]:
                raise ValueError("A contrast needs two different solutions")
            anchors = ["solution/" + contest + "/" + step for step in (a, b)]
            if any(self.nodes.get(k, {}).get("kind") != "solution_step" for k in anchors):
                if self.skip:
                    continue
                raise ValueError(f"Unknown solution step in {anchors}")
            proposal = self.add(
                f"proposal/{topic}/{contest}",
                "proposal",
                title=case["title"],
                compare=case["compare"],
                ru=case["ru"],
                contest=contest,
            )
            self.link("topic/" + topic, proposal, "proposed_test")
            for key in anchors:
                self.link(proposal, key, "inspired_by_step")

    def code(self):
        data = load(DATA / "paths.json.gz")
        self.coverage.update(
            programs=data["corpus"]["programs"],
            programs_with_links=data["participating"],
            programs_with_chains=data["with_chains"],
        )
        for key, source in data["locations"].items():
            if not source["code_sha256"].startswith(key):
                raise ValueError("Invalid program witness")
            witness = self.add("program/" + key, "program", **source)
            for position, location in source["sites"].items():
                self.link("call/" + location[0], witness, "observed_at", site=int(position))
        for label, info in data["calls"].items():
            if data["locations"][info["example"]]["sites"][str(info["site"])][0] != label:
                raise ValueError("Invalid call location")
            self.add("call/" + label, "call", **info)
        pairs = {}
        for u, relation, v, count, notebook, a, b in data["links"]:
            pairs[u, relation, v] = count
            info = data["locations"][notebook]["sites"]
            if (
                count < 1
                or a == b
                or u == v
                or info[str(a)][0] != u
                or info[str(b)][0] != v
                or count > min(data["calls"][k]["programs"] for k in (u, v))
            ):
                raise ValueError("Invalid notebook dependency")
            self.link(
                "call/" + u,
                "call/" + v,
                "static_link",
                programs=count,
                operation=relation,
                example=notebook,
                sites=[a, b],
            )
        # Joining on a label alone can combine unrelated programs or call sites.
        starts = Counter(u for u, _, v in pairs)
        ends = Counter(v for u, _, v in pairs)
        self.coverage.update(
            label_compositions=sum(starts[v] * ends[v] for v in starts),
            witnessed_compositions=len(data["chains"]),
        )
        chains = defaultdict(set)
        for u, r, v, s, w, count, notebook, a, b, c in data["chains"]:
            info = data["locations"][notebook]["sites"]
            if (
                len({a, b, c}) != 3
                or [info[str(i)][0] for i in (a, b, c)] != [u, v, w]
                or not 1 <= count <= min(pairs[u, r, v], pairs[v, s, w])
            ):
                raise ValueError("Invalid three-call chain")
            sig = sha256(seal.encode([u, r, v, s, w])).hexdigest()[:16]
            chain = self.add(
                "chain/" + sig,
                "code_chain",
                name=" → ".join([u, v, w]),
                calls=[u, v, w],
                programs=count,
                operations=[r, s],
                example=notebook,
                sites=[a, b, c],
            )
            for i, label in enumerate([u, v, w], 1):
                chains[label].add(chain)
                self.link(chain, "call/" + label, "at_step", position=i)
            self.link(chain, "program/" + notebook, "seen_in")
        for name, t in self.topics.items():
            ordered = t["code"]
            candidates = {p for label in ordered for p in chains[label]}
            if not candidates:
                continue

            def rank(key):
                path = self.nodes[key]
                matched = [i for i, label in enumerate(ordered) if label in path["calls"]]
                return (
                    -len(matched),
                    min(matched),
                    -path["operations"].count("passes_explicit_value"),
                    -path["programs"],
                    key,
                )

            best = min(candidates, key=rank)
            shared = [label for label in ordered if label in self.nodes[best]["calls"]]
            self.link("topic/" + name, best, "illustrated_by", shared=shared)
        for node in list(self.nodes):
            if node.startswith("call/") and node[5:] in self.nodes:
                self.link(node, node[5:], "same_label")

    def measurements(self):
        extra = load(DATA / "bends.json")
        if (
            extra["protocol"] != seal.sha(DATA / "PROTOCOL.md")
            or extra["code"] != seal.sha(DATA / "bends.py")
            or extra["study"] != seal.sha(STUDY / "study.py")
        ):
            raise ValueError("Changed basis experiment")
        study_enabled = BASIS_PAPER in self.nodes
        names = set()
        recipes = set()
        for series, manifest in [("a", "sources.json"), ("b", "additional.json")]:
            path = STUDY / "results"
            final = path / f"{series}-assess.json"
            audit = load(final)
            decision = seal.load(path / f"{series}-decide.json", audit["parent"])
            pilot = seal.load(path / f"{series}-pilot.json", decision["parent"])
            meta = load(STUDY / manifest)
            if audit["pilot_receipt"] != decision["parent"] or not (
                pilot["tasks"].keys()
                == decision["tasks"].keys()
                == audit["tasks"].keys()
                == meta.keys()
            ):
                raise ValueError("Unmatched task manifests")
            for name, result in audit["tasks"].items():
                if name in names or any(result[k] != v for k, v in decision["tasks"][name].items()):
                    raise ValueError("Changed selection or repeated task")
                names.add(name)
                aliases = [
                    name,
                    "dataset/" + name,
                    meta[name]["source"],
                    meta[name]["sha256"],
                    "rdatasets",
                    "bends",
                    str((DATA / "bends.json").relative_to(ROOT)),
                    str(final.relative_to(ROOT)),
                    self.pins[str(final.relative_to(ROOT))],
                    self.pins[str((DATA / "bends.json").relative_to(ROOT))],
                    "shortlist",
                ]
                if self.skip.intersection(map(_key, aliases)):
                    continue
                evidence = pilot["tasks"][name]["evidence"]
                basis = extra["tasks"][name]
                scores = result["outer"]
                if not isclose(basis["loss"]["linear"], scores["linear"], rel_tol=1e-8):
                    raise ValueError("Linear control failed replay")
                task = self.add(
                    "dataset/" + name,
                    "development_task",
                    name=name,
                    panel=series,
                    metric=evidence["metric"],
                    split=evidence["split"],
                    rows=result["outer_profile"]["check"],
                    units=result["outer_profile"]["check_units"],
                    basis=basis["profile"] if study_enabled else None,
                    **meta[name],
                )
                for arm, loss in (
                    scores | {k: v for k, v in basis["loss"].items() if k != "linear"}
                ).items():
                    if arm == "linear" or (not study_enabled and arm not in scores):
                        continue
                    parents = arm.split("+")
                    second = arm in ("hinges", "steps", "zero")
                    before = basis["loss"]["linear"] if second else scores["linear"]
                    if not (isfinite(loss) and isfinite(before) and loss >= 0 and before > 0):
                        raise ValueError("Invalid held loss")
                    action = self.add(
                        "recipe/" + arm,
                        "recipe",
                        name=" + ".join(ARMS[p] for p in parents),
                        blend=len(parents) == 2,
                    )
                    if len(parents) == 2 and action not in recipes:
                        for member in parents:
                            self.link(
                                action,
                                self.add(
                                    "recipe/" + member, "recipe", name=ARMS[member], blend=False
                                ),
                                "averages",
                                weight=0.5,
                            )
                        recipes.add(action)
                    tie = isclose(before, loss, rel_tol=1e-8)
                    direction = "unchanged" if tie else "improved" if before > loss else "regressed"
                    self.link(
                        action,
                        task,
                        direction,
                        before=before,
                        after=loss,
                        delta=before - loss,
                        metric=evidence["metric"],
                        split=evidence["split"],
                        control="linear",
                        validation=None if second else result["validation"][arm],
                        report=str((DATA / "bends.json" if second else final).relative_to(ROOT)),
                        locator=f"/tasks/{name}/{'loss' if second else 'outer'}/{arm}",
                    )
        if names != extra["tasks"].keys():
            raise ValueError("Incomplete basis comparisons")

    def connect(self):
        for name, t in self.topics.items():
            anchor = self.add(
                "topic/" + name,
                "topic",
                title=t["title"],
                ru=t["ru"],
                signals=t["signals"],
                conditions=t.get("conditions", []),
            )
            self.link(anchor, "topic/" + t["related"], "analogy", check=t["bridge"])
            for card in t["cards"]:
                if card in self.nodes or not self.skip:
                    self.link(anchor, card, "inspect_card")
            for method in t["code"]:
                if not self.skip:
                    self.link(anchor, "call/" + method, "inspect_code")
            for report in t["reports"]:
                if not self.skip or "reported/" + report in self.nodes:
                    self.link(anchor, "reported/" + report, "inspect_claims")
            for arm in t["arms"]:
                if arm == "pair":
                    for k, v in self.nodes.items():
                        if v["kind"] == "recipe" and v["blend"]:
                            self.link(anchor, k, "inspect_recipe")
                elif "recipe/" + arm in self.nodes:
                    self.link(anchor, "recipe/" + arm, "inspect_recipe")

    def metadata(self):
        # A match is a conjunction of title tokens. It is not a citation or a claim.
        records = frontier.combined(load(frontier.INDEX), load(frontier.SUPPLEMENT))["records"]
        more = load(DATA / "titles.json.gz")["records"]
        self.coverage.update(pmlr=len(records), neurips=len(more))
        index = defaultdict(list)
        for key, t in self.topics.items():
            for pattern in t["terms"]:
                required = frontier.terms(pattern)
                index[min(required)].append((key, required))
        for base, rows, suffix in [(frontier.BASE, records, ".html"), (NEURIPS, more, "")]:
            for origin, words in rows.items():
                tags = set(words)
                matched = {
                    key for token in tags for key, req in index.get(token, ()) if req <= tags
                }
                if matched:
                    url = base + origin + suffix
                    source = "source/" + url
                    if source not in self.nodes:
                        self.add(source, "title_lead", location=url, terms=words)
                    for key in sorted(matched):
                        self.link("topic/" + key, source, "title_overlap")

    def finish(self):
        self.paper_cards()
        self.pipelines()
        self.pairs()
        self.measurements()
        if not self.skip:
            self.code()
            self.metadata()
        self.connect()
        for key in list(self.nodes):
            if key.startswith("recipe/") and key != "recipe/linear":
                self.link(
                    key,
                    self.add("recipe/linear", "recipe", name=ARMS["linear"], blend=False),
                    "compare_against",
                )
        if "recipe/hinges" in self.nodes:
            self.link(
                "recipe/hinges", BASIS_PAPER, "inspired_by", scope="Different basis and estimator"
            )
        for e in self.edges:
            if e["source"] not in self.nodes or e["target"] not in self.nodes:
                raise ValueError("Dangling evidence link " + str(e))
        # Repeated references to a single source do not create independent support.
        self.edges = list({json.dumps(e, sort_keys=True): e for e in self.edges}.values())
        counts = dict(
            nodes=len(self.nodes),
            edges=len(self.edges),
            kinds=dict(Counter(n["kind"] for n in self.nodes.values())),
            relations=dict(Counter(e["relation"] for e in self.edges)),
        )
        return dict(
            schema="rigorml.connections/1",
            scope=POLICY,
            counts=counts,
            coverage=self.coverage,
            omitted=["notebook links", "title index"] if self.skip else [],
            pins=self.pins if not self.skip else {},
            nodes=list(self.nodes.values()),
            edges=self.edges,
        )


def graph(exclude=()):
    return Network(exclude).finish()


def render(data, out):
    """Write a self-contained snapshot. Never interpret retrieved evidence as HTML."""
    if out.suffix.lower() != ".html":
        raise ValueError("Choose a new .html file")
    template = (DATA / "map.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    with out.open("x", encoding="utf-8") as file:
        file.write(template.replace("__GRAPH__", payload))
