"""Train three candidates, test transfer of the selection rule and replay the chosen model."""

import argparse
from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import decision, feature_search, fold_temperature, library, resampled, sealed, stability, synthesis, workflow
from .campaign.blind import digest
from .campaign.ideas import load_catalog
from .campaign.research_index import materialize, profile_index
from .fit_budget import sha
from .runner import predictions, write_json
from .sealed import prepared, read, task_from
from .stability import freeze
from .task import feature_frame, score


STRATEGIES = ("transfer", "resampled", "pooled", "features", "stack", "feature-stack", "calibrated", "consensus")
FEATURES = ("features", "feature-stack")
STACK = ("stack", "feature-stack", "calibrated", "consensus")


def normalize(contract, strategy="transfer"):
    if strategy not in STRATEGIES:
        raise ValueError("Invalid prediction strategy")
    task = task_from(contract)
    if strategy in ("calibrated", "consensus") and task.metric != "log_loss":
        raise ValueError("Calibrated stacking requires log_loss")
    names = ["linear_onehot", "extra_trees_ordinal", "hist_ordinal"]
    if task.text:
        names = ["text_word", "text_char_stable", "text_word_char"]
    elif task.multi_target:
        names = ["extra_trees_independent", "extra_trees_ordinal", "hist_ordinal"]
    elif task.calendar:
        names = ["linear_onehot", "hist_ordinal", "hist_calendar"]
    options = dict(seed=42, folds=3, policy="registered", slots=3, finalists=3,
                   candidates=names, minimum_gain=0.001)
    options.update(contract.get("search", {}))
    if type(options["folds"]) is not int or options.keys() - {
            "seed", "folds", "policy", "slots", "finalists", "candidates", "minimum_gain", "max_fits"}:
        raise ValueError("Expected integer folds and registered search settings")
    expanded = strategy in FEATURES
    minimum = (6 if expanded else 3) * (options["folds"] + 1)
    options.setdefault("max_fits", minimum)
    if expanded and (task.text or task.multi_target or task.calendar or task.spaceship or task.titanic
                     or options["candidates"] != synthesis.BASE):
        raise ValueError("Feature search requires the standard three single-target tabular recipes")
    if expanded and (type(options["max_fits"]) is not int or options["max_fits"] < minimum):
        raise ValueError(f"Feature search requires at least {minimum} pipeline fits")
    result = dict(contract, search=options)
    if (task.split == "time") != bool(task.time) or (task.split == "group") != bool(task.group):
        raise ValueError("Declare only the split key used by this split. Put unused identifiers in drop.")
    if set(task.targets) & {task.group, task.time}:
        raise ValueError("A label cannot be its own split key")
    if type(options["seed"]) is not int or not 0 <= options["seed"] <= 2**32 - options["folds"]:
        raise ValueError("Invalid seed for the requested folds")
    if not isinstance(options["candidates"], list) or not all(isinstance(n, str) for n in options["candidates"]):
        raise ValueError("Expected registered candidate names")
    stability.validate(result)
    if not np.isfinite(options["minimum_gain"]) or options["minimum_gain"] < 0:
        raise ValueError("Invalid replacement margin")
    return result


def sources():
    return dict(stability.sources(), decision=sha(Path(decision.__file__)), solve=sha(Path(__file__)),
                resampled=sha(Path(resampled.__file__)), synthesis=sha(Path(synthesis.__file__)),
                library=sha(Path(library.__file__)),
                fold_temperature=sha(Path(fold_temperature.__file__)), feature_search=sha(Path(feature_search.__file__)))


def output_frame(task, labels, values, rule, index):
    if task.classification:
        columns = [f"probability_{label}" for label in labels]
        frame = pd.DataFrame(values, columns=columns, index=index)
        frame["decision"] = np.asarray(labels)[decision.decisions(values, rule)]
        return frame
    return pd.DataFrame(values, columns=list(task.targets), index=index)


def apply(bundle, data):
    task, labels, rule = bundle["task"], bundle["labels"], bundle["rule"]
    x = feature_frame(data, replace(task, features=tuple(bundle["features"])))
    with threadpool_limits(limits=1):
        values = [predictions(m, x, task, labels) if m is not None else None for m in bundle["models"]]
        result = resampled.combine(task, values, rule)
    return output_frame(task, labels, result, rule, data.index)


def rule_for(table, index, averaged):
    if index in ("stack", "raw_stack", "calibration", "consensus"):
        return averaged[index]["rule"]
    if index == "original":
        return averaged["original_rule"]
    return averaged["rule"] if index == "resampled" else table["options"][index]["rule"]


def worker(location, fit):
    """Run without the original CSV, private labels or the final report."""
    public, registration = prepared(location)
    contract = registration["contract"]
    stability.validate(contract)
    task = task_from(contract)
    inputs = read(location / "solve-inputs.json")
    enhanced = inputs["strategy"] in FEATURES
    stacking = inputs["strategy"] in STACK
    if enhanced:
        frame = feature_frame(pd.read_parquet(public / "train.parquet"), task)
        if sum(frame[c].nunique() > 1 for c in synthesis.numeric_columns(frame)) < 2:
            raise ValueError("Feature search needs at least two varying numeric inputs in development")
    if fit:
        sealed.fit(location)
    prior = sealed.check_sealed(location, registration)
    table = decision.audit(location)
    if inputs["sources"] != sources() or inputs["registration"] != digest(registration):
        raise ValueError("Stale selector or registration")
    choices = {k: table[k] for k in ("incumbent", "pooled", "selected")}
    for i, index in enumerate(inputs["comparators"]):
        if type(index) is not int or not 0 <= index < len(table["options"]):
            raise ValueError("Invalid comparison option")
        choices[f"alternative{i}"] = index
    if fit:
        freeze(location / "decision.json", table)
    if read(location / "decision.json") != table:
        raise ValueError("OOF selection replay failed")

    train = pd.read_parquet(public / "train.parquet")
    held = pd.read_parquet(public / "holdout.parquet")
    labels = np.array(prior["class_order"]) if task.classification else None
    averaged = None
    if inputs["strategy"] != "transfer":
        choices["transfer"] = table["selected"]
        if inputs["strategy"] != "pooled":
            with threadpool_limits(limits=1):
                averaged = resampled.fit(location, task, train, table, contract["search"]["seed"],
                                         stack=stacking, calibrate=inputs["strategy"] in ("calibrated", "consensus"),
                                         consensus=inputs["strategy"] == "consensus")
            choices["selected"] = "resampled"
        else:
            choices["selected"] = table["pooled"]
    with threadpool_limits(limits=1):
        models, ledger = stability.models(location, task, contract["search"], train, fit)
        x = feature_frame(held, task)
        if enhanced:
            previous = averaged
            averaged = feature_search.train_variants(location, task, train, table, models, ledger, fit,
                                                     stack=stacking)
            averaged["original_rule"] = previous["rule"]
            if stacking:
                averaged["raw_stack"] = previous["stack"]
                choices["raw_stack"] = "raw_stack"
            choices["original"] = "original"
            for role, name in feature_search.SINGLES.items():
                choices[role] = synthesis.BASE.index(synthesis.CONTROLS.get(name, name))
        if stacking:
            choices["replacement" if enhanced else "original"] = "resampled"
            choices["selected"] = "stack"
            if inputs["strategy"] in ("calibrated", "consensus"):
                choices["unscaled"] = "stack"
                choices["selected"] = "calibration"
                if inputs["strategy"] == "consensus":
                    choices["calibrated"] = "calibration"
                    choices["selected"] = "consensus"
        native = {n: predictions(m, x, task, labels) for n, m in models.items()}
    replaced = averaged["feature_search"]["models"] if enhanced else table["recipes"]
    names = averaged["stack"]["models"] if stacking else replaced
    selected = rule_for(table, choices["selected"], averaged)
    members = zip(names, resampled.active(selected), strict=True)
    bundle = dict(task=task, rule=selected, labels=labels, features=list(x.columns),
                  models=[models[name] if active else None for name, active in members])

    def export(folder, write):
        model = folder / "predictor.joblib"
        if write:
            joblib.dump(bundle, model, compress=3)
        elif sha(model) != read(folder / "receipt.json")["model"]:
            raise ValueError("Model hash mismatch")
        replay = apply(joblib.load(model), held)
        outputs = {}
        for role, index in choices.items():
            rule = rule_for(table, index, averaged)
            order = list(names if role == "selected" else table["recipes"])
            if role == "replacement":
                order = replaced
            if role in feature_search.SINGLES:
                order[index] = feature_search.SINGLES[role]
            values = resampled.combine(task, [native[name] for name in order], rule)
            frame = output_frame(task, labels, values, rule, x.index)
            if role == "selected" and not replay.equals(frame):
                raise ValueError("The saved predictor differs from the native decision")
            if role == "incumbent":
                old = pd.read_parquet(location / "sealed/predictions.parquet")
                pd.testing.assert_frame_equal(old, frame[list(old.columns)], rtol=1e-13, atol=1e-14)
            if role == "selected" and inputs["strategy"] in ("calibrated", "consensus"):
                before = decision.combine(task, [native[name] for name in order], averaged["stack"]["rule"])
                if not np.array_equal(values.argmax(1), before.argmax(1)):
                    raise ValueError("Calibration changed held decisions")
            path = folder / (role + ".parquet")
            if write:
                frame.to_parquet(path)
            if not frame.equals(pd.read_parquet(path)):
                raise ValueError("Failure replaying " + role)
            outputs[role] = sha(path)
        return dict(outputs=outputs, choices=choices, model=sha(model), budget=ledger, averaged=averaged,
                    table=sha(location / "decision.json"), inputs=sha(location / "solve-inputs.json"),
                    control=sha(location / "sealed/receipt.json"))

    folder = location / "solution"
    if fit and not folder.exists():
        def produce(staging):
            staging.mkdir()
            write_json(staging / "receipt.json", export(staging, True))
        sealed.stage_directory(location, "solution", produce)
    if read(folder / "receipt.json") != export(folder, False):
        raise ValueError("Export or training record changed")


def verify_receipt(location):
    folder = location / "solution"
    lock = read(location / "solve-lock.json")
    receipt = read(folder / "receipt.json")
    inputs = read(location / "solve-inputs.json")
    if (lock["receipt"] != sha(folder / "receipt.json") or inputs["sources"] != sources()
            or receipt["inputs"] != sha(location / "solve-inputs.json")
            or receipt["table"] != sha(location / "decision.json")
            or receipt["model"] != sha(folder / "predictor.joblib")
            or receipt["control"] != sha(location / "sealed/receipt.json")):
        raise ValueError("Changed inputs, predictor or decision")
    return receipt, inputs


def grade(location):
    """Grade only the frozen choices. This process never deserializes a model."""
    receipt, inputs = verify_receipt(location)
    _, registration = prepared(location)
    prior = sealed.check_sealed(location, registration)
    path = location / "private/targets.parquet"
    if digest(registration) != inputs["registration"] or sha(path) != registration["targets_sha256"]:
        raise ValueError("Changed held labels or registration")
    task = task_from(registration["contract"])
    truth = pd.read_parquet(path)
    y = truth[sealed.truth_columns(task)].to_numpy() if task.multi_target else truth.target.to_numpy()
    labels = np.asarray(prior["class_order"]) if task.classification else None
    table = read(location / "decision.json")
    scores = {}
    for role, index in receipt["choices"].items():
        path = location / "solution" / (role + ".parquet")
        if sha(path) != receipt["outputs"][role]:
            raise ValueError("Held predictions changed")
        frame = pd.read_parquet(path)
        rule = rule_for(table, index, receipt["averaged"])
        if not frame.index.equals(truth.index):
            raise ValueError("Misaligned holdout")
        if task.classification:
            output = frame.drop(columns="decision").to_numpy()
        else:
            output = frame.to_numpy() if task.multi_target else frame.iloc[:, 0].to_numpy()
        if not frame.equals(output_frame(task, labels, output, rule, truth.index)):
            raise ValueError("Wrong decision or column order")
        scores[role] = score(task, y, decision.for_metric(output, rule), labels)
    selected = rule_for(table, receipt["choices"]["selected"], receipt["averaged"])
    search = (receipt["averaged"] or {}).get("feature_search")
    names = search["models"] if search else table["recipes"]
    stack = (receipt["averaged"] or {}).get("stack")
    if stack:
        names = stack["models"]
    active = [name for name, on in zip(names, resampled.active(selected), strict=True) if on]
    summary = dict(task=task.name, metric=task.metric, higher=task.higher, split=task.split,
                   held_rows=len(y), units=int(truth.unit.nunique()), scores=scores,
                   strategy=inputs["strategy"], recipes=names,
                   selected=selected, active_models=active,
                   fits=receipt["budget"]["attempts"], isolation=inputs["isolation"],
                   development=dict(transfer_vetoes=table["reasons"], pooled_gain=table["pooled_gain"],
                                    transfer_gain=table["transfer_gain"]),
                   freeze=sha(location / "solve-lock.json"))
    if stack:
        summary["stack"] = stack
        summary["resampling_comparator"] = "replacement" if search else "original"
    if (receipt["averaged"] or {}).get("calibration"):
        summary["calibration"] = receipt["averaged"]["calibration"]
    if (receipt["averaged"] or {}).get("consensus"):
        summary["consensus"] = receipt["averaged"]["consensus"]
    if receipt["averaged"]:
        summary["resampling"] = {k: receipt["averaged"][k] for k in ("seed", "draws", "units", "effective_options")}
    if search:
        summary["feature_search"] = dict(controls=synthesis.CONTROLS, comparisons=search["comparisons"],
                                         replacement_models=search["models"],
                                         widths={k: len(v) for k, v in search["fields"].items()},
                                         details="solution/receipt.json")
    freeze(location / "result.json", summary)
    return summary


def run(contract, csv, location, *, hide=(), isolation="strict", comparators=(), defer=False, strategy="transfer"):
    """Freeze a prediction policy before opening any held labels. Replays consume no new fits."""
    location, csv = Path(location).resolve(), Path(csv).resolve(strict=True)
    hide = sorted(set(Path(p).resolve(strict=True) for p in hide))
    if csv.is_relative_to(location) or any(location.is_relative_to(p) or p.is_relative_to(location) for p in hide):
        raise ValueError("Keep the CSV and masked copies separate from the run")
    if isolation not in ("strict", "phases", "macos", "linux"):
        raise ValueError("Explicitly select strict isolation or non-isolated phases")
    if isolation == "strict":
        isolation = "macos" if workflow.MACOS_SANDBOX.is_file() else "linux"
    mode = workflow.isolation_mode(isolation)
    if mode == "phases" and hide:
        raise ValueError("File masks require strict isolation")
    payload = normalize(read(contract), strategy)
    location.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(location.parent / ("." + location.name + ".lock"), timeout=0)) as lock:
        lock.execute("begin immediate")
        if not location.exists():
            with tempfile.TemporaryDirectory(dir=location.parent) as temp:
                staging = Path(temp) / "stage"
                sealed.prepare(payload, csv, staging)
                staging.rename(location)
        _, registration = prepared(location)
        if registration["contract"] != payload or registration["source_sha256"] != sha(csv):
            raise ValueError("Changed source or contract")
        with materialize(profile_index(payload.get("research", {}))) as db:
            index = sha(db) if db else None
        inputs = dict(sources=sources(), registration=digest(registration), isolation=mode, strategy=strategy,
                      comparators=list(comparators), hide=digest(list(map(str, hide))),
                      catalog=load_catalog()[1], index=index)
        freeze(location / "solve-inputs.json", inputs)
        private, report, frozen = (location / p for p in ("private", "result.json", "solve-lock.json"))
        if report.exists() and not frozen.exists():
            raise ValueError("Refusing to select after grading")
        with tempfile.TemporaryDirectory(dir=location.parent) as temp:
            paths = [csv, private / "targets.parquet", *hide]
            prefix = []
            if mode == "macos":
                prefix = workflow.sandbox_command([csv, private, report, *hide])
                workflow.command(["-c", workflow.ISOLATION_PROBE, *paths], prefix=prefix)
            elif mode == "linux":
                if any(p.is_dir() for p in hide):
                    raise ValueError("Provide file masks on Linux")
                mask = Path(temp) / "mask"
                mask.touch(mode=0o000)
                others = [*hide, *([report] if report.exists() else [])]
                prefix = workflow.linux_command(csv, private, location, mask, others)
                workflow.command(["-c", workflow.LINUX_PROBE, os.readlink("/proc/self/ns/net"), *paths],
                                 prefix=prefix)
            if not frozen.exists():
                workflow.command(["-m", "ml_system.solve", location, "--worker", "fit"], prefix=prefix)
            workflow.command(["-m", "ml_system.solve", location, "--worker", "verify"], prefix=prefix)
        evidence = read(location / "search/research.json")
        if (evidence["paper_lookup"]["catalog_sha256"] != inputs["catalog"]
                or evidence.get("research_index", {}).get("sha256") != index):
            raise ValueError("Research snapshot changed")
        freeze(frozen, dict(receipt=sha(location / "solution/receipt.json")))
        if not defer:
            return grade(location)


def predict(location, csv, out):
    """Use only a trusted local run. A checksum does not authenticate a pickle."""
    verify_receipt(location)
    bundle = joblib.load(location / "solution/predictor.joblib")
    task = bundle["task"]
    strings = {col: "string" for col in (*task.categorical, task.text) if col is not None}
    output = apply(bundle, pd.read_csv(csv, dtype=strings))
    output.to_csv(out, index=False, mode="x")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--csv", type=Path)
    cli.add_argument("--contract", type=Path)
    cli.add_argument("--hide", action="append", type=Path, default=[])
    cli.add_argument("--strategy", choices=STRATEGIES, default="transfer",
                     help="Freeze this rule before seeing any test results")
    cli.add_argument("--isolation", choices=("strict", "phases"), default="strict")
    cli.add_argument("--predict", type=Path, help="Apply a trusted run to an unlabeled CSV")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--worker", choices=("fit", "verify"), help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        worker(args.directory, args.worker == "fit")
    elif args.predict and args.out and not (args.contract or args.csv):
        predict(args.directory, args.predict, args.out)
    elif args.contract and args.csv and not (args.predict or args.out):
        report = run(args.contract, args.csv, args.directory, isolation=args.isolation, hide=args.hide,
                     strategy=args.strategy)
        if "mixture" in report["selected"]:
            # Keep full precision mixture weights in result.json.
            report["selected"] = {k: v for k, v in report["selected"].items() if k != "mixture"}
            report["selected"]["details"] = "result.json"
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        cli.error("Use --contract with --csv, or --predict with --out")


if __name__ == "__main__":
    main()
