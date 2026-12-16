"""Optional transfer of development-only experiment ranks across disjoint families.

Supply one row per family and a common menu of lower-is-better development losses.
Callers must group related data under one family and exclude time-ineligible trials.
No raw examples, remote requests, generated code or training on audit results.
"""

from collections import Counter
import math
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor


def validate(bank, queries, menu):
    if not bank or not queries or len(menu) < 3 or len(set(menu)) != len(menu):
        raise ValueError("Require disjoint panels and at least three distinct methods")
    if set(bank) & set(queries):
        raise ValueError("Shared family between source and query")
    keys = set(next(iter(bank.values()))["profile"]["stats"])
    seen = set()
    for family, row in [*bank.items(), *queries.items()]:
        if not str(family).strip() or not row["dev"] or row["dev"] in seen:
            raise ValueError("Missing or repeated input fingerprint")
        seen.add(row["dev"])
        profile = row["profile"]
        if (
            set(profile["stats"]) != keys
            or not keys
            or not all(math.isfinite(x) for x in profile["stats"].values())
        ):
            raise ValueError("Incompatible numeric profiles")
        traits = profile["traits"]
        if (
            not traits
            or len(set(traits)) != len(traits)
            or not all(isinstance(t, str) and t for t in traits)
        ):
            raise ValueError("Require distinct named traits")
        if family in bank:
            results = row["results"]
            if set(results) != set(menu) or not all(
                math.isfinite(v["loss"]) for v in results.values()
            ):
                raise ValueError("Incomplete source menu")
        elif "results" in row:
            raise ValueError("Query profiles cannot carry results")


def graph(bank, queries):
    """Two-hop walk from query to trait to source, splitting mass over incident edges."""
    docs = [set(r["profile"]["traits"]) for r in bank.values()]
    degree = Counter(t for doc in docs for t in doc)
    orders = []
    for q in queries.values():
        traits = set(q["profile"]["traits"])
        weights = [
            math.fsum(1 / degree[t] for t in traits & doc) / len(traits) for doc in docs
        ]
        orders.append(
            [
                j
                for j in sorted(range(len(docs)), key=lambda i: -weights[i])
                if weights[j] > 0
            ]
        )
    return orders


def recommend(bank, queries, menu, *, policy="global", orders=None):
    """Return three candidates per query and disclose any no-match fallback."""
    validate(bank, queries, menu)
    table = rankdata(
        [[r["results"][m]["loss"] for m in menu] for r in bank.values()], axis=1
    )
    if policy == "graph":
        orders = graph(bank, queries)
    elif policy == "global":
        orders = [list(range(len(bank))) for _ in queries]
    elif policy == "learned":
        names = sorted(next(iter(bank.values()))["profile"]["stats"])

        def matrix(rows):
            return [[x["profile"]["stats"][k] for k in names] for x in rows.values()]

        fitted = ExtraTreesRegressor(n_estimators=128, random_state=3905, n_jobs=1).fit(
            matrix(bank), table
        )
        scores = fitted.predict(matrix(queries))
        orders = [list(range(len(bank))) for _ in queries]
    elif policy != "external" or orders is None:
        raise ValueError("Expected graph, global, learned or external rankings")
    choices = {}
    for i, (query, order) in enumerate(zip(queries, orders, strict=True)):
        if len(set(order)) != len(order) or any(
            type(j) is not int or not 0 <= j < len(bank) for j in order
        ):
            raise ValueError("Unknown or duplicate source")
        fallback = not order
        ids = order if policy in ("global", "learned") else order[:3]
        if fallback:
            ids = list(range(len(bank)))
        avg = scores[i] if policy == "learned" else table[ids].mean(axis=0)
        choices[query] = dict(
            methods=[menu[j] for j in np.argsort(avg, kind="stable")[:3]],
            sources=[list(bank)[j] for j in ids],
            fallback=fallback,
        )
    return choices
