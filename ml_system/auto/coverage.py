"""Census of the bundled evidence. Counts from different collections must not be added."""

from collections import Counter
import json

from .. import idea_sources, methods, papers
from ..campaign import effects, ideas, literature, measured, solutions
from ..campaign.expanded import Expanded
from ..semantic_catalog import _key


def inventory():
    cards = methods.cards()
    entries, _, stats = solutions.catalog()
    claims = effects.checked_effects()
    notes = Expanded()
    verified = notes.verify()
    graphs = [r for r in notes.rows if r[2] > 0]
    indexed = list(idea_sources.records())
    notebook_hashes = {r["normalized_sha256"] for r in indexed if r["kind"] == "notebook"}
    dataset = json.loads(ideas.CATALOG.read_bytes())
    registered = [
        r
        for fname in dataset["graph_files"]
        for r in json.loads((ideas.CATALOG.parent / fname).read_bytes())
    ]
    papers1 = papers.load()
    papers2 = literature.load_papers(ideas.CATALOG.parent / dataset["paper_catalog"])
    ids = {_key("https://arxiv.org/abs/" + k) for k in papers1}
    refs = {_key(p["url"]) for p in papers2.values()}
    experiments = {}
    for test in measured.TESTS:
        score = measured.measured(test)["scores"]
        experiments[test] = {
            k: dict(
                wins=s["wins"],
                losses=s["losses"],
                tasks=len(s["task_gain"]),
                ties=len(s["task_gain"]) - s["wins"] - s["losses"],
            )
            for k, s in score.items()
        }
    ranked = [r for r in entries if r["kind"] != "directory"]
    return dict(
        scope="Offline snapshot. Collections overlap. Static code, stated outcomes and reproduced local scores are different units.",
        methods=dict(
            cards=len(cards),
            distinct_urls=len({_key(x["url"]) for x in cards}),
            by_type=Counter(x["kind"] for x in cards),
        ),
        notebook_index=dict(
            **verified,
            nonempty_graphs=len(graphs),
            graph_contests=len({s for r in graphs for s in r[3]}),
            ranked_author_programs_in_search=len(notebook_hashes),
            program_contests=len(notes.contests),
            ranked_author_programs=sum(bool(r[-1]) for r in notes.rows),
            ranked_author_graphs=sum(bool(r[-1]) for r in graphs),
        ),
        sources=dict(
            by_type=Counter(x["kind"] for x in entries),
            contests=stats["contests"],
            ranked_contests=len({x["contest"] for x in ranked}),
            slots=len({(x["contest"], x["rank"]) for x in ranked}),
            contests_with_all_ten_ranks=sum(
                n == 10 for n in Counter(c for c, _ in {(x["contest"], x["rank"]) for x in ranked}).values()
            ),
            annotated_graphs=len({(g["slug"], g["rank"]) for g in registered}),
            annotated_contests=len({g["slug"] for g in registered}),
        ),
        papers=dict(
            page_anchored=len(ids), idea_catalog=len(refs), distinct_normalized_urls=len(ids | refs)
        ),
        claims=dict(
            reported_changes=len(claims),
            reports=len({c["url"] for c in claims}),
            contests=len({c["contest"] for c in claims}),
            by_panel_result=Counter(r for c in claims for r in c["outcomes"].values()),
        ),
        search=dict(
            records=len(indexed),
            ids=len({i["id"] for i in indexed}),
            method_labels=len({i["method"] for i in indexed}),
            by_type=Counter(i["kind"] for i in indexed),
            marked_caution=sum(bool(i.get("caution")) for i in indexed),
        ),
        ten_task_development_panel=experiments,
    )
