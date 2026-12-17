"""Group reader judgments by testable claim, then remove each evidence family."""

from collections import defaultdict
from pathlib import Path

from . import fieldwork, passages
from .explore import address, key


def register(actions, record):
    record.add_argument(
        "--claim", help="One proposition in a specific setting, shared across checks"
    )
    record.add_argument(
        "--reading",
        nargs=3,
        metavar=("SNAPSHOT", "SHA256", "PASSAGE"),
        help="Pin a passage from research inspect and derive its citation",
    )
    p = actions.add_parser(
        "weigh", help="Review opposing claims and dependence on individual experiments"
    )
    p.add_argument("folder", type=Path)
    p.add_argument("--expect")


def add(a):
    row = {
        k: v
        for k, v in vars(a).items()
        if k not in ("folder", "action", "claim", "reading")
    }
    if a.claim is not None:
        key(a.claim)
        row["claim"] = a.claim.strip()
    if a.reading:
        if fieldwork.load(a.folder)[0]["mode"] == "blind":
            raise ValueError("No passages in blind mode")
        if row["url"] or row["status"] not in {"primary", "counter", "lead"}:
            raise ValueError(
                "Use a finding without a separate URL for a pinned passage"
            )
        folder, pin, number = a.reading
        info, _, rows = passages.replay(Path(folder), pin)
        number = int(number)
        if not 1 <= number <= len(rows):
            raise ValueError("Passage outside document")
        r = rows[number - 1]
        row.update(
            url=info["url"],
            locator=f"{r['section']} passage {number} {row['locator']}".strip(),
            reading=dict(
                snapshot=pin,
                body=info["body_sha256"],
                number=number,
                passage=r["sha256"],
                accessed=info["accessed"],
                kind=info["kind"],
            ),
        )
    fieldwork.record(a.folder, row)


def families(rows):
    # An article and its mirror may also be linked through another study ID.
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, r in rows.items():
        ids = [
            "origin:" + key(r["origin"]),
            "url:" + address(r["url"], ledger=True).split("#")[0],
        ]
        if "reading" in r:
            ids.append("body:" + r["reading"]["body"])
        for x in ids:
            parent[root(x)] = root(i)
    return {i: root(i) for i in rows}


def balance(support, counter):
    if support and counter:
        state = "conflict"
    elif support:
        state = "support_only"
    elif counter:
        state = "challenge_only"
    else:
        state = "unresolved"
    return dict(support_families=support, counter_families=counter, state=state)


def weigh(a):
    spec, rows, head = fieldwork.load(a.folder)
    if a.expect and a.expect != head:
        raise ValueError("Changed research ledger")
    indexed = {
        i: r
        for i, r in enumerate(rows, 1)
        if r["status"] in {"primary", "counter", "lead"}
    }
    assigned = defaultdict(list)
    for i, r in indexed.items():
        if "claim" in r:
            assigned[key(r["claim"])].append(i)
    groups = families(indexed)
    table = []
    for ids in assigned.values():
        members = defaultdict(list)
        for i in ids:
            members[groups[i]].append(i)
        signs = {
            g: {indexed[i]["status"] for i in subset} for g, subset in members.items()
        }
        support = sum("primary" in group for group in signs.values())
        counter = sum("counter" in group for group in signs.values())
        base = balance(support, counter)
        removal = []
        for g, subset in members.items():
            trial = balance(
                support - ("primary" in signs[g]), counter - ("counter" in signs[g])
            )
            removal.append(
                dict(
                    without=subset,
                    changes_state=trial["state"] != base["state"],
                    **trial,
                )
            )
        next_step = {
            "conflict": "Match populations, dates, cost and comparator. Run the test separating the two explanations.",
            "support_only": "Search for failed replication, corrections or an independent negative control.",
            "challenge_only": "Check whether the claimed failure holds where the mechanism should work.",
            "unresolved": "Locate a primary measurement or run an independent control.",
        }[base["state"]]
        table.append(
            dict(
                claim=indexed[ids[0]]["claim"],
                **base,
                evidence=[dict(record=i, **indexed[i]) for i in ids],
                remove_one=removal,
                unpinned=[i for i in ids if "reading" not in indexed[i]],
                next_check=next_step,
                tests=list(dict.fromkeys(indexed[i]["test"] for i in ids)),
            )
        )
    return dict(
        ledger=head,
        topic=spec["topic"],
        claims=table,
        unassigned=[i for i, r in indexed.items() if "claim" not in r],
        access_gaps=fieldwork.audit(a.folder, head)["gaps"],
        scope="Reader judgments only. An origin, shared URL or identical document links records. Different families may still share data. Inspect each comparison before deciding.",
    )
