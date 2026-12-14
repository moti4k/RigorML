"""Small transferable history for one explicit, reproducible classification contract."""
from pathlib import Path
import json
from math import log10

from .idea_memory import fingerprint, order, summarize

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "system" / "priority"
SCOPE = dict(domain="numeric-iid-classification", metric="balanced_accuracy",
             direction="max", baseline="scaled-logistic-balanced-v1")
MENU = ("linear", "shrink", "radial", "near", "extra", "forest", "boost")


def traits(profile):
    return dict(rows=min(1., log10(1+profile["n"])/4), dimensions=min(1., log10(1+profile["p"])/3),
                multiclass=float(profile["classes"] > 2), low_cardinality=profile["low_cardinality"],
                balance=min(1., profile["smallest_class"]*profile["classes"]),
                missing=profile["missing"], collinearity=profile["max_abs_corr"],
                signal=profile["max_univariate_eta_squared"])


def history():
    data = json.loads((ROOT / "development.json").read_text())
    contract = json.loads((ROOT / "protocol.json").read_text())
    if set(data) != set(contract["development"]) or set(data).intersection(contract["evaluation"]):
        raise ValueError("Unexpected prior families")
    for name, row in data.items():
        split = fingerprint([contract["sources"][name], contract["split_seed"], contract["cap"], contract["group"]])
        for method in MENU[1:]:
            summary = row["models"][method]
            yield dict(**SCOPE, family=name, traits=traits(row["profile"]), method=method,
                       control=row["models"]["linear"]["score"], candidate=summary["score"],
                       half_width=summary["half_width"], margin=contract["min_effect"],
                       split_sha256=split, report="pmlb-development/"+name, panel="paired-development")


def recommend(profile, extra=(), exclude=()):
    stats = summarize(dict(**SCOPE, traits=traits(profile)), [*history(), *extra], exclude)
    return [{"id": key, "weight": stats.get(key, {}).get("adjustment", 0.)} for key in order(MENU, stats)]
