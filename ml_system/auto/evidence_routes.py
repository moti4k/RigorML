"""Small, auditable views of the joined graph for the source-review branch."""

from collections import Counter, defaultdict
from math import isclose, log
import re
from statistics import median
import unicodedata

from . import connections, frontier


def tokens(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold().replace("ё", "е"))


def matches(words, pattern):
    """Match phrase order and explicit word prefixes, never internal substrings."""
    parts = pattern.split()
    return any(
        all(
            (word.startswith(atom[:-1]) if atom.endswith("*") else word == atom)
            for word, atom in zip(words[i:], parts)
        )
        for i in range(len(words) - len(parts) + 1)
    )


def rank(topics, question):
    words = tokens(question)
    hits = []
    for topic, d in topics.items():
        phrases = [p for p in d["signals"] if matches(words, p)]
        conditions = d.get("conditions", [])
        if conditions:
            found = [
                next((item for item in choices if matches(words, item)), None)
                for choices in conditions
            ]
            if all(found):
                phrases.append(" + ".join(found))
        if phrases:
            hits.append((topic, phrases))
    return sorted(hits, key=lambda hit: (-sum(len(p.split()) ** 2 for p in hit[1]), hit[0]))


def readings(query, skip, limit):
    """A separate title search also covers topics without curated routes."""
    if skip:
        return []
    query = frontier.expanded(query)
    if not query:
        return []
    records = frontier.combined(
        connections.load(frontier.INDEX), connections.load(frontier.SUPPLEMENT)
    )["records"]
    titles = connections.load(connections.DATA / "titles.json.gz")["records"]
    candidates = []
    counts = Counter()
    for base, data, suffix in [
        (frontier.BASE, records, ".html"),
        (connections.NEURIPS, titles, ""),
    ]:
        for key, row in data.items():
            overlap = query.intersection(row)
            if overlap:
                counts.update(overlap)
                candidates.append((overlap, row, base + key + suffix))
    n = len(records) + len(titles)

    def score(entry):
        return sum(log(n / counts[t]) for t in sorted(entry[0])) / (0.5 + len(entry[1]) / 14)

    candidates.sort(key=lambda hit: (-score(hit), hit[2]))
    return [
        dict(url=url, terms=row, matched=sorted(shared)) for shared, row, url in candidates[:limit]
    ]


def summary(matches):
    """Only compare one fixed recipe against one control. Never vote by number of blends."""
    counts = Counter()
    examples = {}
    changes = []
    seen = set()
    for e in matches:
        if e["target"] in seen:
            raise ValueError("Repeated task in a single recipe")
        seen.add(e["target"])
        relative = e["delta"] / e["before"]
        state = e["relation"]
        counts[state] += 1
        changes.append(relative)
        if state not in examples or abs(relative) > abs(examples[state]["fraction"]):
            examples[state] = dict(
                task=e["target"],
                metric=e["metric"],
                split=e["split"],
                before=e["before"],
                after=e["after"],
                fraction=relative,
                report=e["report"],
                locator=e["locator"],
            )
    if not changes:
        return None
    return dict(
        control=matches[0]["control"],
        outcomes=dict(counts),
        median_loss_reduction=median(changes),
        extremes=examples,
    )


def against(chosen, baseline):
    by_task = {e["target"]: e for e in baseline}
    compared = []
    for e in chosen:
        ref = by_task[e["target"]]
        if (e["split"], e["metric"]) != (ref["split"], ref["metric"]) or ref["after"] <= 0:
            raise ValueError("Unmatched task controls")
        before, after = ref["after"], e["after"]
        status = (
            "unchanged"
            if isclose(after, before, rel_tol=1e-8)
            else "improved" if after < before else "regressed"
        )
        compared.append(
            dict(e, before=before, delta=before - after, control=ref["source"], relation=status)
        )
    result = summary(compared)
    if result:
        for record in result["extremes"].values():
            ref = by_task[record["task"]]
            record.update(control_report=ref["report"], control_locator=ref["locator"])
    return result


class Review:
    def __init__(self, graph):
        self.nodes = {n["id"]: n for n in graph["nodes"]}
        self.out = defaultdict(list)
        self.incoming = defaultdict(list)
        for e in graph["edges"]:
            self.out[e["source"]].append(e)
            self.incoming[e["target"]].append(e)

    def edges(self, key, *kinds):
        return [e for e in self.out[key] if e["relation"] in kinds]

    def linked(self, key, kind):
        return [e["target"] for e in self.edges(key, kind)]

    def witness(self, calls):
        # The program id and site indices are enough to replay this via notebooks --show.
        for key in calls:
            candidates = self.edges(key, "static_link") + [
                e for e in self.incoming[key] if e["relation"] == "static_link"
            ]
            if candidates:
                edge = max(candidates, key=lambda e: e["programs"])
                row = self.nodes["program/" + edge["example"]]
                return dict(
                    **edge,
                    url=row["url"],
                    code_sha256=row["code_sha256"],
                    locations=[row["sites"][str(i)] for i in edge["sites"]]
                )
        if calls:
            info = self.nodes[calls[0]]
            row = self.nodes["program/" + info["example"]]
            return dict(
                **info,
                url=row["url"],
                code_sha256=row["code_sha256"],
                locations=[row["sites"][str(info["site"])]]
            )
        return None

    def chain_example(self, anchor):
        examples = self.edges(anchor, "illustrated_by")
        if not examples:
            return None
        match = examples[0]
        path = self.nodes[match["target"]]
        program = self.nodes["program/" + path["example"]]
        return dict(
            **path,
            matched_calls=match["shared"],
            url=program["url"],
            code_sha256=program["code_sha256"],
            locations=[program["sites"][str(i)] for i in path["sites"]],
            scope="Static example for the named operations only. No task match or effect established."
        )

    def context(self, ident):
        """One-hop neighbors are valid only inside the same source pipeline."""
        paths = []
        for step in self.linked(ident, "draws_on_step") + [
            e["source"] for e in self.incoming[ident] if e["relation"] == "uses_method"
        ]:
            paths.append(self.step(step))
        return paths

    def step(self, key):
        team = self.nodes[key.rsplit("/", 1)[0]]
        return dict(
            **self.nodes[key],
            parents=[e["source"] for e in self.incoming[key] if e["relation"] == "feeds"],
            children=self.linked(key, "feeds"),
            rank=team["rank"],
            rank_evidence=team["rank_evidence"]
        )

    def semantic(self, query, exclude, limit):
        try:
            from ..semantic import retrieve
        except ImportError as err:
            raise ValueError("Semantic review needs the optional research dependencies") from err
        hits = []
        for r in retrieve(query, exclude=exclude, limit=limit):
            key = r["id"]
            node = self.nodes[key]
            hits.append(
                dict(
                    **node,
                    score=r["score"],
                    requires=r["requires"],
                    conflicts=r["conflicts"],
                    paths=self.context(key)[:2],
                    sources=self.linked(key, "documented_by")[:2],
                    related_topics=[
                        e["source"] for e in self.incoming[key] if e["relation"] == "inspect_card"
                    ]
                )
            )
        return hits

    def packet(self, name, why, metric=None, split=None):
        def contrasts(key):
            return [
                e
                for e in self.edges(key, "improved", "regressed", "unchanged")
                if (not metric or e["metric"] == metric) and (not split or e["split"] == split)
            ]

        anchor = "topic/" + name
        cards = self.linked(anchor, "inspect_card")
        rows = self.linked(anchor, "inspect_recipe")
        paths = self.linked(anchor, "inspect_code")
        studies = self.linked(anchor, "motivated_by")
        bridge = self.edges(anchor, "analogy")[0]
        history = {}
        for recipe in rows:
            edges = contrasts(recipe)
            # An individual result per task cannot establish an ensemble-wide effect.
            if not self.nodes[recipe]["blend"]:
                history[recipe] = summary(edges)
                if recipe == "recipe/hinges":
                    for other in ("hist", "shallow", "extra"):
                        baseline = contrasts("recipe/" + other)
                        history[recipe + " vs " + other] = against(edges, baseline)
        claims = []
        for label in self.linked(anchor, "inspect_claims"):
            for e in self.edges(label, "author_reports"):
                ref = self.nodes[e["target"]]
                claims.append(
                    dict(
                        id=ref["id"],
                        outcomes=e["outcomes"],
                        change=ref["mechanism"],
                        source=self.linked(ref["id"], "documented_by")[0],
                    )
                )
        claims.sort(key=lambda c: "worse" not in c["outcomes"].values())
        local = []
        steps = []
        for card in cards:
            for e in self.edges(card, "improved", "regressed", "unchanged", "retested"):
                local.append(
                    dict(
                        id=card,
                        comparison=self.nodes[e["target"]],
                        delta=e["delta"],
                        scope=self.nodes[card]["scope"],
                        action=self.nodes[card]["action"],
                        reports=self.linked(card, "documented_by"),
                    )
                )
            steps.extend(self.context(card))
        local.sort(key=lambda c: c["delta"] >= 0)
        return dict(
            topic=name,
            title=self.nodes[anchor]["title"],
            ru=self.nodes[anchor]["ru"],
            proposals_from_ranked_steps=[
                dict(
                    **self.nodes[p],
                    examples=[self.step(s) for s in self.linked(p, "inspired_by_step")],
                    status="Proposed test. Rank describes the full submission."
                )
                for p in self.linked(anchor, "proposed_test")
            ],
            matched=why,
            papers_and_proposed_tests=[self.nodes[k] for k in studies],
            alternative=dict(topic=bridge["target"], check=bridge["check"]),
            cards=cards,
            local_comparisons=local,
            development_vs_controls=history,
            blend_recipes=[r for r in rows if self.nodes[r]["blend"]],
            reported_only=claims[:2],
            ranked_example=next(iter(steps), None),
            code_only=self.witness(paths),
            chain_example=self.chain_example(anchor),
            related_title_count=len(self.linked(anchor, "title_overlap")),
        )


def find(query=None, *, topic=None, exclude=(), limit=3, semantic=False, metric=None, split=None):
    if (topic is None) == (query is None) or not 1 <= limit <= 10:
        raise ValueError("Use one query or exact topic with limit 1–10")
    graph = connections.graph(exclude)
    topics = connections.load(connections.DATA / "topics.json")
    if topic is not None:
        if topic not in topics:
            raise ValueError("Unknown topic. Choose from " + ", ".join(sorted(topics)))
        chosen = [(topic, ["explicit"])]
        query = " ".join(topics[topic]["terms"])
    else:
        if not query.strip() or len(query) > 2000:
            raise ValueError("Use a nonempty question up to 2000 characters")
        chosen = rank(topics, query)
    review = Review(graph)
    neighbors = review.semantic(query, exclude, limit) if semantic else []
    # Keep explicit matches first. A source may introduce another mechanism, even
    # when the question contains no aliases for that mechanism.
    if semantic and topic is None:
        known = {k for k, _ in chosen}
        for entry in neighbors:
            for path in entry["related_topics"]:
                key = path.split("/", 1)[1]
                if key not in known:
                    chosen.append((key, ["via " + entry["id"]]))
                    known.add(key)
    result = [review.packet(k, via, metric, split) for k, via in chosen[:limit]]
    return dict(
        scope=graph["scope"],
        omitted=graph["omitted"],
        recipe_filter=dict(metric=metric, split=split),
        routes=result,
        related_methods=neighbors,
        other_topics=[k for k, _ in chosen[limit:]],
        unreviewed_titles=readings(query, graph["omitted"], limit),
        next=(
            "Test a competing explanation on matched units. Keep the independent proposal separate."
            if result or neighbors
            else "No curated match. Inspect primary literature and the data before proposing an experiment."
        ),
    )
