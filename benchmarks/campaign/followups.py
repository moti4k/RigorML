"""Verify the later study receipts without replacing earlier pilot scores."""
from math import isclose, sqrt
from pathlib import Path
from statistics import median

import numpy as np

from ml_system.fit_budget import sha
from ml_system.sealed import read

HERE = Path(__file__).resolve().parent
SYSTEM = HERE.parent/"system"
ML = HERE.parents[1]/"ml_system"
C74 = HERE/"reports/mle-progress-c74.json"
C80 = HERE/"reports/mle-probability-c80.json"
C81 = SYSTEM/"probability-transfer-results-c81.json"
C82 = HERE/"reports/mle-documents-c82.json"
C83 = HERE/"reports/documents-oof-c83.json"
DIGESTS = {
    C80: "1a17b21609ebf7946ba761bc03a56707e4baf0198a5073ca16be10abe7266ec2",
    C81: "1e5e2ad8bada55c144f2adbaa425f8a5af27dd53024c472d01739a93612ca222",
    C82: "4fe056d9b50e84d6f7c3148856da69621785d89ba5cfd90b2395156a4e2b892e",
    C83: "6fd429ba2222dc5a444a8b0617e617bf41ef8ef7565571fd6294f754cd26b90a",
}


def require(ok, what):
    if not ok:
        raise ValueError(f"Follow-up verification failed for {what}")


def probabilities(data, transfer):
    from benchmarks.system.probability_transfer_grade import verdict
    require(sha(C74) == data["previous"] and sha(HERE/"probability_trial.py") == data["frozen"]["driver"]
            and sha(HERE/"probability_grade.py") == data["evaluator"], "C80 inputs")
    fits = {"shared": 0, "independent": 0}
    out = {}
    for case, values in data["cases"].items():
        left, right = [data["frozen"]["runs"][k+"/"+case] for k in fits]
        require(left["selection"] == right["selection"] and left["forecasts"] == right["forecasts"]
                and len(left["forecasts"]) == 18, f"{case} reuse")
        for key in fits:
            fits[key] += data["frozen"]["runs"][key+"/"+case]["fits"]["budget"]["attempts"]
        scores = []
        for seed, row in values["results"].items():
            chosen = row["choice"]
            hashes = left["forecasts"]
            require(left["selection"][seed]["selected"] == chosen
                    and hashes[seed+"-selected.csv"] == hashes[f"{seed}-{chosen}.csv"]
                    and row["held"][chosen] == row["held"]["selected"], "C80 choices")
            scores.append(row["held"]["selected"]["log_loss"])
        out[case] = dict(scores=scores, passed=values["selected_pass"])
    require(fits == dict(shared=16, independent=24), "C80 attempts")
    design = transfer["frozen"]["design"]
    spec = SYSTEM/"probability-transfer-c81.json"
    require(sha(spec) == design["protocol"] and sha(ML/"probability_guard.py") == design["guard"]
            and sha(SYSTEM/"probability_transfer.py") == design["source"]
            and sha(SYSTEM/"probability_transfer_grade.py") == transfer["evaluator"], "C81 implementation")
    for filename, checksum in design["implementation"]["code"].items():
        require(sha(ML/filename) == checksum, filename)
    cases = transfer["cases"]
    summary = verdict(cases, read(spec))
    require(summary == transfer["verdict"], "C81 verdict")
    for key, row in cases.items():
        scores = row["scores"]
        require(scores["guarded"]["largest_increase"] <= np.log(2)+1e-12, key)
        for label, item in scores.items():
            require(isclose(scores["linear"]["log_loss"] - item["log_loss"],
                            item["vs_linear"]["mean"], abs_tol=1e-12), key+"/"+label)
    return dict(C80=dict(estimator_fits=fits, matched_files=36, selected=out, transfer=data["transfer_gate"]),
                C81=dict(**summary, rows=sum(c["test"] for c in design["cases"].values()),
                         guard_costs_mean_loss=[k for k, v in cases.items()
                                                if v["guard_gain"]["mean"]["mean"] < -1e-12]))


def verify_groups(audit):
    """Reconstruct the pooled RMSE and paired interval from page errors without Torch."""
    rows, seen = [], set()
    for block in audit["folds"]:
        values = np.asarray(block["errors"])
        groups = set(values[:, 3])
        require(not groups & seen, "overlapping held templates")
        seen.update(groups)
        rows.extend(block["errors"])
        for i, key in enumerate(("local", "raw")):
            score = sqrt(values[:, i].sum()/values[:, 2].sum())
            require(isclose(score, block["summary"][key]), "fold RMSE")
    a, b, counts, idx = np.array(rows).T
    require((len(rows), len(seen), counts.sum()) == (115, 36, 22670280), "C83 coverage")
    result = audit["total"]
    for errors, label in ((a, "local"), (b, "raw")):
        require(isclose(sqrt(errors.sum()/counts.sum()), result[label]), "pooled RMSE")
    totals = [np.bincount(idx.astype(int), weights=x) for x in (a, b, counts)]
    draws = np.random.default_rng(audit["seed"]).integers(len(seen), size=(2000, len(seen)))
    base, raw, n = [v[draws].sum(axis=1) for v in totals]
    ci = np.quantile(np.sqrt(base/n)-np.sqrt(raw/n), [.025, .975])
    require(np.allclose(ci, result["gain"]["interval95"], atol=1e-12, rtol=0), "template bootstrap")
    return result


def build():
    for path, digest in DIGESTS.items():
        require(sha(path) == digest, path.name)
    ledger, mixed, transfer, doc, audit = map(read, [C74, C80, C81, C82, C83])
    require(ledger["revision"] == doc["revision"] == mixed["revision"]
            and doc["task"] in ledger["unmeasured"]["low"], "suite identity")
    for file, value in audit["code"].items():
        parent = ML if file == "document_regression.py" else HERE/"tasks" if file.endswith(".json") else HERE
        require(sha(parent/file) == value, file)
    design = doc["frozen"]["design"]
    require(doc["evaluator"] == audit["code"]["documents_grade.py"]
            and design["prepared"] == audit["inputs"]
            and sha(HERE/"tasks/mle-documents-c82.json") == design["task"], "document inputs")
    numbers = []
    for seed, row in doc["frozen"]["decisions"].items():
        require(min(row["rmse"], key=row["rmse"].get) == row["selected"]
                and row["diagnostics"]["group"]["same_template"] == 0, "template holdout")
        value = doc["rows"][seed]
        numbers.append(value["rmse"])
        level = next((t for t in ("gold", "silver", "bronze")
                      if value["rmse"] <= doc["thresholds"][t+"_threshold"]), None)
        require(value["reference_tier"] == level, "archived threshold")
    return dict(**probabilities(mixed, transfer), C82=dict(task=doc["task"], scores=numbers,
                median=median(numbers), held_pages=doc["pages"], seen_templates_in_pages=doc["pages_seen"]),
                C83=verify_groups(audit), coverage=dict(measured=len(ledger["measured"])+1,
                total=ledger["denominator"]["split75"], passing_all_seeds=ledger["tasks_passing_every_seed"]
                + int(all(v <= doc["thresholds"]["bronze_threshold"] for v in numbers)),
                scope="Local pilots. Retests excluded from coverage. No official agent rank."))
