"""Direct evidence links with local digests. No inference of causality from popularity."""

from collections import Counter
import re
from ..semantic_catalog import allowed_rows, exclusion_keys
from ..observations import REPORTS
from .seal import sha


def graph(exclude=(), keys=()):
    rows = allowed_rows(exclusion_keys(exclude))
    entries = {r["id"]: r for r in rows if not keys or r["id"] in keys}
    if set(keys) - entries.keys():
        raise ValueError("Unknown or excluded method")
    nodes = {}
    links = []
    root = REPORTS.parents[1]
    checked = {}

    def node(k, kind, **props):
        nodes[k] = dict(id=k, kind=kind, **props)
        return k

    for key, r in entries.items():
        node(
            key,
            "method",
            title=r["title"],
            scope=r["scope"],
            action=r["experiment"],
            mechanism=r["mechanism"],
            evidence=r.get("evidence_type", "documented"),
            decision=r["decision"],
        )

        def edge(target, label, **attrs):
            links.append(dict(source=key, target=target, relation=label, **attrs))

        for ref in r["references"]:
            path = ref[0]
            direct = not path.startswith(("https://", "http://"))
            dest = node("source/" + path, "source", location=path)
            digests = [v for v in ref[1:] if re.fullmatch("[0-9a-f]{64}", v)]
            verified = False
            if direct and key.startswith("observed:"):
                actual = (root / path).resolve()
                if not actual.is_relative_to(REPORTS.resolve()):
                    raise ValueError("Observation outside reports")
                if path not in checked:
                    checked[path] = sha(actual)
                if digests != [checked[path]]:
                    raise ValueError("Changed evidence")
                verified = True
            edge(dest, "documented_by", digests=digests, local_match=verified, locator=r.get("locator"))
        for k, rel in (("requires", "requires"), ("conflicts", "conflicts_with"), ("steps", "follows")):
            for condition in sorted(set(r[k])):
                edge(node("condition/" + condition, "condition", name=condition), rel)
        if r["parent"] in entries:
            edge(r["parent"], "derived_from")
        for family in r["provenance"]:
            edge(node("family/" + family, "population", name=family), "draws_from")
        if key.startswith("observed:"):
            before, after = r["observed"]
            change = r["delta"]
            target = node(
                "comparison/" + key,
                "comparison",
                metric=r["metric"],
                higher_is_better=r["higher_is_better"],
                control=r["control"],
                candidate=r["candidate"],
                before=before,
                after=after,
            )
            edge(
                target,
                "improved" if change > 0 else "regressed" if change < 0 else "unchanged",
                delta=change,
            )
            if later := r.get("follow_up"):
                check = node(
                    "follow_up/" + key, "comparison", metric=r["metric"],
                    higher_is_better=r["higher_is_better"], **later
                )
                delta = (later["after"] - later["before"]) * (1 if r["higher_is_better"] else -1)
                edge(check, "retested", delta=delta, decision=r["decision"])
    return dict(
        schema="rigorml.trace/1",
        nodes=list(nodes.values()),
        edges=links,
        counts=dict(
            methods=len(entries),
            verified_local_reports=len(checked),
            relations=dict(Counter(e["relation"] for e in links)),
        ),
        scope="Measured directions apply to the stated comparison. Local matches check bytes. External citations require review. No automatic promotion.",
    )
