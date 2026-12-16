"""Anonymous Codex ballots. Neither target score nor source identity is in the packet."""

import json
from pathlib import Path
from ml_system.lab_agents import codex
from .tasks import MENU, SOURCES, TARGETS, digest, save

MODEL = "gpt-6.3-astra"
INSTRUCTION = """Rank the three distinct pipeline keys you would try in order to minimize out-of-sample binary log loss for each query. The first is also evaluated alone. The three may be compared by development cross-validation. No tuning. No prose. Return each list as a comma-separated string. You can reason from the task or ignore the reports."""
INFO = """Profiles use development data only. Standardization after median imputation and one-hot encoding inside each split. Width after expansion. Minority, missing, exact input duplicates, columns with <=10 unique values (discrete), columns with absolute correlation >.8 with another column (redundant), cells beyond 3 SD (outliers) are fractions. Separation is the largest absolute difference of class means in SD units. Local excess is same-label frequency over five nearest distinct inputs minus chance agreement. Source losses are pooled 3-fold out-of-fold BINARY LOG LOSS, lower is better."""


def views(snapshot):
    if list(snapshot["bank"]) != list(map(str, SOURCES)) or list(
        snapshot["queries"]
    ) != list(map(str, TARGETS)):
        raise ValueError("Unexpected participant set")

    def profile(row):
        return row["profile"]["stats"]

    bank = {
        f"s{i}": dict(
            profile=profile(row),
            loss={m: round(row["results"][m]["loss"], 6) for m in MENU},
        )
        for i, row in enumerate(snapshot["bank"].values())
    }
    queries = {
        f"q{i}": profile(row) for i, row in enumerate(snapshot["queries"].values())
    }
    return bank, queries


def decode(answer, queries, allowed):
    if set(answer) != set(queries):
        raise ValueError("Incomplete ballot")
    choices = {}
    for q, s in answer.items():
        keys = [v.strip() for v in s.split(",")]
        if len(keys) != 3 or len(set(keys)) != 3 or not set(keys) <= set(allowed):
            raise ValueError("Invalid reader ranking")
        choices[q] = keys
    return choices


def call(root, name, queries, reports, *, stage=False, reader=codex):
    packet = dict(info=INFO, menu=MENU, queries=queries, reports=reports)
    prompt = (
        INSTRUCTION
        if not stage
        else """Select the three most relevant distinct source keys for each query. The next reader will get losses only for those sources to choose methods minimizing binary log loss. No prose. Return each list as a comma-separated string."""
    )
    path = root / (name + ".json")
    key = digest([packet, prompt, MODEL, "high"])
    if path.exists():
        r = json.loads(path.read_bytes())
        if key != r["key"]:
            raise ValueError("Stale packet")
    else:
        answer, receipt = reader(
            packet, prompt, list(queries), model=MODEL, effort="high", timeout=240
        )
        r = dict(key=key, answer=answer, receipt=receipt)
        save(path, r)
    return decode(r["answer"], queries, reports if stage else MENU)


def collect(snapshot, root, reader=codex):
    root.mkdir(exist_ok=True)
    bank, queries = views(snapshot)
    orders = {}
    for name, evidence in (("data_only", {}), ("direct", bank)):
        orders[name] = call(root, name, queries, evidence, reader=reader)
        print(name, "ready", flush=True)
    selected = call(
        root,
        "shortlist",
        queries,
        {k: row["profile"] for k, row in bank.items()},
        stage=True,
        reader=reader,
    )
    orders["hierarchy"] = {}
    for q, profile in queries.items():
        subset = {k: bank[k] for k in selected[q]}
        orders["hierarchy"].update(
            call(root, "focus_" + q, {q: profile}, subset, reader=reader)
        )
        print(q, "ready", flush=True)
    return orders


if __name__ == "__main__":
    collect(json.loads(Path("profiles.json").read_bytes()), Path("ballots"))
