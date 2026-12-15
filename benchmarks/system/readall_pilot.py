"""Read the same eligible inventory in a fresh context per form, then grade by exact ID."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from ml_system.readall import digest, inventory, packet, review
from ml_system.semantic import _index
from .semantic_pilot import CASES, FORMS, REPORT


def grading(ballot):
    cases = json.loads(CASES.read_bytes())
    form = ballot["form"]
    archive = {488: True, 611: "v2"}.get(ballot["count"], False)
    name = "semantic-results-v2.json" if archive == "v2" else "semantic-results-v1.json"
    known = json.loads((REPORT.with_name(name) if archive else REPORT).read_bytes())
    catalogue = sha256(json.dumps(_index((), archive=archive)[0], sort_keys=True).encode()).hexdigest()
    if sha256(CASES.read_bytes()).hexdigest() != known["cases_sha256"] or catalogue != known["catalog_sha256"]:
        raise ValueError("Changed benchmark")
    if ballot["queries"] != [c[form] for c in cases] or ballot["count"] != known["records"]:
        raise ValueError("Different query set or inventory size")
    rows = inventory(seed=ballot["seed"], archive=archive)
    ids = {r["id"] for r in rows}
    request, _ = packet(ballot["queries"], rows, ballot["seed"])
    if (ballot["inventory"] != digest([r["id"] for r in rows]) or digest(request) != ballot["packet"]
            or any(len(row) > 5 or len(row) != len(set(row)) or not set(row) <= ids for row in ballot["choices"])):
        raise ValueError("Invalid catalogue, prompt payload or ranked choices")
    ranks = {}
    for case, ids in zip(cases, ballot["choices"], strict=True):
        target = case["expected"]
        rank = ids.index(target) + 1 if target in ids else 0
        ranks[case["case"]] = rank if target else -int(bool(ids))
    pos = [ranks[c["case"]] for c in cases if c["expected"]]
    neg = [ranks[c["case"]] for c in cases if not c["expected"]]
    return dict(hit1=pos.count(1), hit5=sum(i > 0 for i in pos), correct_abstentions=neg.count(0),
                mrr5=round(sum(1/i for i in pos if i)/len(pos), 4), ranks=ranks)


def run(form, seed, model, destination):
    cases = json.loads(CASES.read_bytes())
    queries = [case[form] for case in cases]
    ballot = dict(form=form, queries=queries, **review(queries, seed=seed, model=model))
    with destination.open("x") as f:
        json.dump(ballot, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return grading(ballot)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--form", choices=FORMS, default="ru")
    cli.add_argument("--seed", type=int, default=113)
    cli.add_argument("--model")
    args = cli.parse_args()
    result = run(args.form, args.seed, args.model, args.out)
    result.pop("ranks")
    print(result)
