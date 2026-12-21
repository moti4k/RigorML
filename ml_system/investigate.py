"""Research the contract, audit development data and register falsifiable experiments."""
import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path

import pandas as pd

from .campaign import briefing, effects, ideas, literature, measured, solutions
from .campaign.notebooks import scope
from .exploration import describe
from .metric_policy import challenger


def research(text, task, metric, group=None, time=None, exclude=(), available=(), unavailable=()):
    """No frame is available at this stage. All retrieval is local and source-filtered."""
    if not text.strip() or not metric.strip():
        raise ValueError("Provide the task and evaluation metric")
    cards, digest = briefing.catalog()
    traits = ["tabular-input", "supervised-" + task, *available]
    if group:
        traits.append("repeated-entities")
    if time:
        traits.append("time-order")
    query = text + " " + metric
    # A single generic word can otherwise route a numeric table to an image,
    # simulator or forecasting experiment. Match the task type as well.
    result = briefing.search(cards, query + " tabular " + task, traits, unavailable, "all",
                             len(cards), [scope(term) for term in exclude])
    selected = result["ready"][:5]
    pending = {"high-cardinality-input"}
    if task == "classification" and metric.lower().replace(" ", "_") in ("logloss", "log_loss", "nll", "brier"):
        pending.update({"class-probabilities", "calibration-set"})
    selected.extend(row for row in result["needs_data"]
                    if set(row["unverified_capabilities"]) <= pending)
    papers = literature.load_papers(effects.ROOT / "investigation-papers-c85.json")
    # Require a mechanism or scope term. Matching a contest title alone is insufficient.
    specific = effects.tokens(text) - ideas.PAPER_STOP_WORDS - set(
        "predict predicting prediction classify estimate task from classification accuracy regression "
        "model features method using training data label target score improve validation loss "
        "paired balance values прогноза прогноз модель для предсказать признаков данных".split())
    reports = [r for r in effects.search(query, exclude=exclude, limit=10000)
               if specific & effects.tokens(" ".join([r["method"], r["change"], r["control"]]))][:4]
    for card in selected:
        if card["unverified_capabilities"]:
            continue
        for record in card["evidence"]:
            if record.get("kind") == "paper_analysis":
                papers.setdefault(record["id"], record)
    return dict(contract=[text, task, metric, group, time, sorted(available), sorted(unavailable)],
                solution_paths=[] if exclude or unavailable else solutions.related(text),
                catalog_sha256=digest, papers=list(papers.values()), team_reports=reports,
                task_ideas=[{k: row[k] for k in ("id", "mechanism", "experiment", "unverified_capabilities",
                                                  "scope", "competitions")} for row in selected],
                constraints=["Document collection, release times and prediction unit before feature work.",
                             "Keep every learned transform inside the fit fold. Reserve an untouched assessment.",
                             "Repeated selection, sampling and distribution shift are distinct failure modes."],
                excluded=sorted(set(exclude)))


def tests(profile, task, metric, *, k=5, group=None, time=None):
    if not 1 <= k <= 30:
        raise ValueError("Choose 1 to 30 tests")
    split = "Hold equal feature signatures together and check independence before row CV."
    if group:
        split = "Hold out whole source groups. Fit preprocessing and encoders only on training groups."
    if time:
        split = ("Use rolling origins, group simultaneous timestamps and purge labels crossing the cutoff. "
                 "Verify release delays." + (" Carry history only within a known group." if group else ""))
    options = []
    cols = profile["predictors"]
    n = profile["rows"]
    num = [c for c, p in cols.items() if p["kind"] == "numeric" and not p.get("constant")]
    cat = [c for c, p in cols.items() if p["kind"] == "categorical" and not p.get("constant")]
    training = "Hold model, data, folds, seed and compute fixed except for the stated change."
    score_check = (f"Reject if pooled out-of-fold {metric} fails to improve against the control, "
                   "or if the gain reverses on the independent repeat.")

    def propose(key, method, why, control, change, check, cost="low", *, audit=False):
        options.append(dict(id=key, method=method, observation=why, control=control, change=change,
                            cost=cost, split=split, compare=training, falsifier=check if audit else check + " " + score_check,
                            kind="audit" if audit else "experiment"))

    if profile["blockers"]:
        for i, block in enumerate(profile["blockers"]):
            propose(f"resolve-{i+1}", "validation:source-integrity", block, "Original development contract",
                    "Quarantine suspect fields or repair the split. Rerun the same audit.",
                    "Keep model fitting blocked until the identified violation is resolved.", audit=True)
        return options[:k]
    if group and not time:
        propose("group-transfer", "validation:grouped-cv", f"{profile['groups']['count']} source groups",
                "Existing split and the same baseline", "Test with entire sources withheld.",
                "Any source crossing the boundary invalidates the run. A score drop measures transfer difficulty.",
                audit=True)
    if time:
        propose("availability", "validation:time-series-cv", f"{profile['chronology']['time_points']} distinct times",
                "Current input construction", "Truncate raw input at each decision and replay the prefix.",
                "Reject any feature or prediction that changes when later events are removed.", audit=True)
        propose("window-shape", "features:window-trend", "Input has an explicit clock.",
                "Use the most recent completed summaries.", "Replace them with level, slope and residual spread.",
                "Require a complete causal window. Check performance separately at each forecast horizon.")
    if profile["drift_flags"]:
        propose("period-robustness", "features:stability-filter",
                f"{len(profile['drift_flags'])} marginal changes exceed the diagnostic threshold.",
                "Keep all verified inputs.", "Drop the flagged block selected inside the training fold.",
                "Compare worst-period and aggregate results. Marginal drift alone cannot identify label shift.")
    if profile["duplicate_inputs"]["excess_rows"]:
        propose("source-weights", "training:group-weighting", "Repeated feature vectors occur in development.",
                "Uniform row weights", "Equalize total mass per verified duplicate source.",
                "Run only if the metric or deployment gives sources equal weight. Audit conflicting targets.")
    if any(v["missing"] > 0 for v in cols.values()):
        propose("missingness", "preprocessing:missing-value-imputation", "Development fields have missing values.",
                "Fold-local imputation", "Keep imputation and append binary missing indicators.",
                "Reject if indicators only track collection periods or post-outcome actions.")
    if any(cols[c]["mean_characters"] > 35 for c in cat):
        propose("text-granularity", "features:tfidf", "Long strings may be free text. Confirm semantics first.",
                "Word TF-IDF and linear head", "Append character TF-IDF to the same head.",
                "Audit template overlap and compare the rare-token slice.", "medium")
    if any(cols[c]["unique"] > 15 and not cols[c].get("possible_id") for c in cat):
        propose("category-pooling", "preprocessing:one-hot-encoding", "Categorical cardinality exceeds 15.",
                "Fold-local one-hot encoding", "Pool infrequent levels before encoding.",
                "Check rare and unseen categories separately.")
    if any(cols[c].get("tail_fraction", 0) > .05 for c in num):
        propose("tail-scale", "preprocessing:robust-scaling", "At least one numeric input has heavy outer tails.",
                "Standardized linear control", "Use median and interquartile scaling in the same model.",
                "Examine both high-amplitude and central observations. Leave raw labels intact.")
    if profile["correlated_pairs"] or len(num) * 10 > n:
        propose("regularization", "model:ridge-regression", "Redundant dimensions or few examples per input.",
                "Standardized linear control", "Increase its L2 penalty tenfold.",
                "Check coefficient stability across folds and loss on low-frequency classes or tails.")
    if len(num) >= 2 and len(num) <= 24:
        propose("interactions", "features:polynomial-interactions", f"{len(num)} varying numeric features.",
                "Additive linear control", "Append pairwise products of standardized inputs.",
                "Check input units and keep the original regularization.", "medium")
    if 1 <= len(num) <= 32 and n <= 12000:
        propose("locality", "model:nearest-neighbors", "Modest sample and numeric dimension allow local comparisons.",
                "Standardized linear control", "Compare a distance-weighted neighbor predictor.",
                "Exclude duplicate neighbors across folds and inspect sparse regions.", "medium")
    if num or cat:
        propose("partitions", "model:extra-trees", f"{len(num)} numeric and {len(cat)} categorical dimensions.",
                "Linear baseline with the same encoder", "Compare a shallow ensemble of randomized trees.",
                "Check whether nonlinear gains survive another split.", "medium")
        propose("boosting", "model:histogram-boosting", "A tabular baseline can miss threshold interactions.",
                "Same preprocessed linear control", "Train a small fixed-budget histogram gradient booster.",
                "Audit rare splits and matches to source membership.", "medium")
    if task == "classification" and metric.casefold().replace(" ", "_") in ("logloss", "log_loss", "nll", "brier"):
        propose("calibration", "postprocessing:probability-calibration", "The metric scores probabilities.",
                "Frozen out-of-sample logits", "Fit temperature on a separate inner calibration split.",
                "Check class ordering and the worst group. Avoid any validation label in calibration.")
    if not options:
        raise ValueError("No informative features for a supported test")
    return options[:k]


def prioritize(tests_for_data, prior, eda, task, metric, k, time, available, unavailable):
    """Match the reviewed research to observed prerequisites. Separate audits from the trial budget."""
    audits = [p for p in tests_for_data if p["kind"] == "audit"]
    if eda["blockers"]:
        return audits, []
    trials = [p for p in tests_for_data if p["kind"] == "experiment"]
    if not trials:
        return audits, []
    split = trials[0]["split"]
    # Prefer individually manipulable interventions. Record evidence without pooling task scores.
    for key, method, why, control, change, reject in [
        ("regularization", "model:ridge-regression", "Measure linear shrinkage before adding model complexity.",
         "Linear model with standard L2", "Increase L2 tenfold with the encoder unchanged.",
         "Check coefficient stability across repeats."),
        ("oof-average", "ensemble:score-averaging", "A different representation may leave complementary errors.",
         "Stronger single selected on inner folds", "Average two aligned, compatible OOF predictors equally.",
         "Refit both within the outer split. Reject on excessive latency or weaker worst-group performance."),
    ]:
        if not any(r["id"] == key for r in trials):
            trials.append(dict(id=key, method=method, observation=why, control=control, change=change,
                               compare=trials[0]["compare"], cost="medium", split=split, kind="experiment",
                               falsifier=f"{reject} Reject if pooled held {metric} does not improve on both repeats."))
    traits = {"supervised-" + task, "tabular-input", *available}
    if time:
        traits.add("time-order")
    if any(v["kind"] == "categorical" and v["unique"] > 15 and not v.get("possible_id")
           for v in eda["predictors"].values()):
        traits.add("high-cardinality-input")
    if traits.intersection(unavailable):
        raise ValueError("Declared capabilities contradict observed roles")
    links = {"class-temperature-scaling": "calibration",
             "pool-infrequent-categories": "category-pooling"}
    evidence = {r["id"]: r for r in prior["task_ideas"]}
    extras = {
        "lag-features": ("features:lag-or-lead", "Inputs available at the cutoff without target history"),
        "direct-horizon": ("model:direct-horizon", "Recursive multi-step predictor"),
        "ordered-categorical-statistics": ("preprocessing:target-encoding", "Fold-local one-hot encoding"),
        "nb-log-ratios-for-text": ("features:tfidf", "Binary n-gram logistic regression"),
    }
    by_id = {r["id"]: r for r in trials}
    for ref, study in evidence.items():
        required = set(study["unverified_capabilities"])
        if not required <= traits or required.intersection(unavailable):
            continue
        if ref in links and links[ref] in by_id:
            by_id[links[ref]]["idea"] = ref
        if ref in extras and (ref not in ("lag-features", "direct-horizon") or time):
            method, control = extras[ref]
            trials.append(dict(id=ref, method=method, observation=study["mechanism"], control=control,
                               change=study["experiment"], cost="medium", split=split, kind="experiment",
                               compare=trials[0]["compare"], idea=ref,
                               falsifier=f"Require improved {metric} on two repeats. {study['scope']}"))
    # Broad task-family matches should not override specific diagnostics.
    priority = {"availability", "period-robustness", "source-weights", "missingness", "window-shape"}
    trials = [t for t in trials if not (t["id"] == "calibration" and
              (time or {"class-probabilities", "calibration-set"}.intersection(unavailable)))]
    for study in trials:
        study["requires_check"] = []
        if study["id"] == "regularization" and task == "classification":
            study["method"] = "model:logistic-regression"
        if study["id"] == "partitions":
            study["change"] = "Compare randomized trees with minimum leaf size two."
        if study["id"] == "calibration":
            study["requires_check"] = sorted({"class-probabilities", "calibration-set"} - traits)
        if study["id"] == "oof-average":
            study["requires_check"] = ["aligned-oof-predictions"]
    trials.sort(key=lambda t: 0 if t["id"] in priority else 1 if t.get("idea") else 2)
    return audits, trials[:k]


def frame_digest(frame):
    """Bind the plan to schema, values and multiplicities, independent of row order."""
    schema = [(key, str(frame[key].dtype)) for key in frame]
    hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    canonical = hashes[hashes.argsort()].astype("<u8", copy=False).tobytes()
    return sha256(json.dumps(schema).encode() + canonical).hexdigest()


def plan_digest(report):
    payload = {k: v for k, v in report.items() if k != "plan_sha256"}
    return sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()

def plan(text, frame, target, *, task, metric, ids=(), group=None, time=None, reference=None, k=5,
         exclude=(), use_notebooks=True, prior=None, available=(), unavailable=()):
    if prior is None:
        prior = research(text, task, metric, group, time, exclude, available, unavailable)
    if (prior["excluded"] != sorted(set(exclude)) or
            prior["contract"] != [text, task, metric, group, time, sorted(available), sorted(unavailable)]):
        raise ValueError("Research scope changed")
    eda = describe(frame, target, task=task, group=group, time=time, ids=ids, reference=reference)
    if not 1 <= k <= 30:
        raise ValueError("Choose 1 to 30 tests")
    audits, proposals = prioritize(tests(eda, task, metric, k=30, group=group, time=time),
                                    prior, eda, task, metric, k, time, available, unavailable)
    if use_notebooks:
        from .campaign.expanded import Expanded
        catalog = Expanded()
    for test in proposals:
        test["local_test"] = measured.measured(test["id"], exclude) if task == "classification" and not time else None
        test["reports"] = [r for r in effects.search(test["method"], exclude=exclude, limit=64)
                           if r["method"] == test["method"]][:3]
        if use_notebooks:
            test["code"] = catalog.examples(test["method"], exclude=exclude, limit=2)
    result = dict(task=text, metric=metric, target=target, objective=task, group=group, time=time,
                  identifiers=list(ids), requested=k, status="review_required" if eda["blockers"] else "planned",
                  available=sorted(available), unavailable=sorted(unavailable), research=prior, development=eda,
                  audits=audits, hypotheses=proposals)
    if not eda["blockers"] and not exclude:
        if policy := challenger(task, metric):
            result["challenger"] = policy
    result["data_sha256"] = frame_digest(frame)
    result["contrast_sha256"] = frame_digest(reference) if reference is not None else None
    result["plan_sha256"] = plan_digest(result)
    return result


def html(plan, outcomes=None):
    """Self-contained, escaped view with no remote assets, scripts or original row values."""
    e = escape
    def url(raw):
        return e(raw) if raw.startswith("https://") else "#"
    dev = plan["development"]
    if outcomes is not None and outcomes.get("plan_sha256") != plan["plan_sha256"]:
        raise ValueError("Different plan and outcome receipts")
    status = "development results" if outcomes is not None else plan["status"]
    out = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
           '<link rel="icon" href="data:,">',
           '<title>RigorML · Development review</title><style>body{font:16px/1.5 system-ui;color:#172d40;'
           'max-width:980px;margin:3em auto;padding:0 1em}h2{border-top:2px solid #16665c;padding-top:1em}'
           'summary{cursor:pointer;padding:7px}b{color:#17665e}table{width:100%;text-align:left}td{padding:4px}'
           'i{background:#207969;display:inline-block;width:7%;margin-right:1px}article{padding:0 1em;'
           'border-left:3px solid #ccdfe0}small{overflow-wrap:anywhere}strong{color:#a73513}</style></head><body>',
           f'<b>RigorML · {e(status)}</b><h1>{e(plan["task"])}</h1>',
           f'<small>{e(plan["plan_sha256"])}</small><h2>1. Research</h2>']
    out.append(f'<p>Target <b>{e(plan["target"])}</b> · {e(plan["objective"])} · {e(plan["metric"])}</p>')
    if outcomes is not None:
        out.append('<p><a href="#outcomes">Jump to the paired results ↓</a></p>')
    if policy := plan.get("challenger"):
        out.append(f'<p>Optional comparison against {e(policy["control"])} · {e(policy["rationale"])}</p>'
                   f'<pre>{e(policy["command"])}</pre>')
    for row in plan["research"].get("solution_paths", []):
        path = " → ".join(row["path"])
        out.append(f'<details><summary>{e(row["title"])} · #{row["rank"]}</summary>{e(path)}'
                   f'<p>Proposed comparison · {e(row["test"])}</p><a href="{url(row["url"])}">Source</a></details>')
    for p in plan["research"]["papers"]:
        out.append(f'<details><summary>{e(p["title"])}</summary>{e(p["reported_finding"])} '
                   f'{e(p["limitations"])} <a href="{url(p["url"])}">Source</a></details>')
    out.append(f'<h2>2. Development</h2>{int(dev["rows"]):,} rows · {int(dev["columns"])} predictors')
    for name in ("target", "groups", "chronology", "duplicate_inputs", "drift_flags", "correlated_pairs"):
        if values := dev[name]:
            out.append(f'<details><summary>{e(name.replace("_"," ").title())}</summary>'
                       f'<small>{e(json.dumps(values, ensure_ascii=False))}</small></details>')
    for notice in dev["blockers"] + dev["warnings"]:
        out.append(f'<p><strong>{e(notice)}</strong></p>')
    out.append('<table><tr><th>Input</th><th>Distinct</th><th>Missing</th><th>Histogram or top counts</th></tr>')
    for key, c in dev["predictors"].items():
        bars = [int(n) for n in c.get("histogram", c.get("top_counts", []))]
        glyphs = "".join(f'<i title="{v}" style="height:{v*36/max(max(bars),1):.1f}px"></i>' for v in bars)
        out.append(f'<tr><td>{e(key)}</td><td>{int(c["unique"])}</td><td>{c["missing"]:.1%}</td><td>{glyphs}</td></tr>')
    out.append('</table><h2 id="outcomes">3. Matched tests</h2>')
    if outcomes is not None:
        out.append(f'<p>{e(outcomes["scope"])}</p><p>{e(outcomes["control"])} · {outcomes["fits"]} fits · '
                   f'{outcomes["shared_control_fits_saved"]} duplicate fits avoided</p>')
        out.append('<table><tr><th>One change</th><th>Gain by repeat</th><th>Decision</th></tr>')
        for item in outcomes["tests"]:
            values = "<br>".join(e(metric) + " · " + " / ".join(f"{n:+.5f}" for n in changes)
                                 for metric, changes in item["gains"].items())
            out.append(f'<tr><td>{e(item["change"])}</td><td>{values}</td>'
                       f'<td>{e(item["development"].replace("_", " "))}</td></tr>')
        out.append('</table>')
        for name, why in outcomes["skipped"].items():
            out.append(f'<p>Skipped {e(name)} · {e(why)}</p>')
        for panel in outcomes["panels"]:
            for name, series in panel["results"].items():
                if series["warnings"]:
                    out.append(f'<p><strong>{e(name)} · {panel["seed"]} · '
                               f'{e(", ".join(series["warnings"]))}</strong></p>')
    for i, row in enumerate(plan["audits"] + plan["hypotheses"], 1):
        out.append(f'<article><h3>{i}. {e(row["change"])}</h3><b>{e(row["observation"])}</b>'
                   f'<p>Control · {e(row["control"])}</p>{e(row["split"])}<p>{e(row["falsifier"])}</p>')
        if row.get("requires_check"):
            out.append("<p>Verify · " + e(", ".join(row["requires_check"])) + "</p>")
        if local := row.get("local_test"):
            out.append("<p>Earlier held comparisons · " + e(local["caution"]) + "</p>")
            for metric, counts in local["scores"].items():
                out.append(f'<p>{e(metric)} · {counts["wins"]} wins, {counts["losses"]} losses, '
                           f'mean gain {counts["mean_gain"]:+.6f}</p>')
        for r in row.get("reports", []):
            signs = ", ".join(f"{key} {value}" for key, value in r["outcomes"].items())
            out.append(f'<p><a href="{url(r["url"])}">Team #{int(r["rank"])}</a> · {e(signs)}. '
                       f'{e(r["change"])} vs {e(r["control"])}. {e(r["scope"])}</p>')
        for ref in row.get("code", []):
            pos = ", ".join(f"{int(s[1]) or 'script'}/{int(s[2])}" for s in ref["sites"])
            out.append(f'<p><a href="{url(ref["url"])}">Static example · {e(ref["id"])}</a> '
                       f'<small>Cell/line · {pos}</small></p>')
            for route in ref.get("connected", []):
                start, relation, end = route["path"]
                out.append(f'<div><small>{e(start)} → {e(end)} · {e(relation)}</small></div>')
        out.append('</article>')
    out.append('</body></html>')
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--csv", type=Path, required=True, help="Labeled development rows only")
    parser.add_argument("--contrast", type=Path, help="Optional second development slice without the target")
    parser.add_argument("--target", required=True)
    parser.add_argument("--task", choices=["classification", "regression"], required=True)
    parser.add_argument("--metric", required=True)
    parser.add_argument("--id", action="append", default=[])
    parser.add_argument("--group")
    parser.add_argument("--time")
    parser.add_argument("--available", action="append", default=[])
    parser.add_argument("--unavailable", action="append", default=[])
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--no-notebooks", action="store_true")
    args = parser.parse_args()
    try:
        prior = research(args.text, args.task, args.metric, args.group, args.time, args.exclude,
                         args.available, args.unavailable)
        result = plan(args.text, pd.read_csv(args.csv), args.target, task=args.task, metric=args.metric,
                      group=args.group, time=args.time, ids=args.id, exclude=args.exclude, prior=prior,
                      k=args.k, reference=pd.read_csv(args.contrast) if args.contrast else None,
                      use_notebooks=not args.no_notebooks, available=args.available, unavailable=args.unavailable)
        if args.html:
            with args.html.open("x", encoding="utf-8") as out:
                out.write(html(result))
        from .studio.session import publish
        publish(proposals=len(result["hypotheses"]), blockers=len(result["development"]["blockers"]))
        print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))
        if result["development"]["blockers"]:
            raise SystemExit(2)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
