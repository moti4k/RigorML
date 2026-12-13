"""C109. Lock all original pipelines, then research, challenge, freeze and audit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ml_system import challenge as ch
from ml_system.fit_budget import sha
from ml_system.sealed import read

from . import decision_data, decision_validation

HERE = Path(__file__).parent / "challenge"
ORIGINAL = HERE / "control.py"
BRIEFS = {
    "ionosphere": "Classify radar returns with calibrated probabilities from continuous measurements",
    "wine": "Classify wine cultivar from chemical measurements in a small numeric dataset",
    "concrete": "Predict concrete strength from mix proportions and curing age with repeated mix groups",
    "amazon_cells": "Classify sentiment in short product reviews from unstructured text",
    "sms": "Detect spam in short text messages with imbalanced labels and repeated messages",
    "airfoil": "Predict airfoil noise from continuous acoustic and geometric measurements",
    "youtube": "Classify spam in short comments from unseen videos using text probabilities",
    "seoul": "Forecast bike demand from calendar and weather features under chronological drift",
    "bikes": "Predict bike rental counts over time from weather and calendar features",
}


def prepare(root):
    root.mkdir(exist_ok=True, parents=True)
    (root / "raw").mkdir(exist_ok=True)
    jobs = {}
    for loader in (decision_data, decision_validation):
        spec = read(loader.SPEC)
        for example in spec["cases"]:
            name = example["name"]
            if name not in BRIEFS:
                continue
            source = spec["sources"][example["source"]]
            frame, task, _ = loader.load(example, source, root / "raw")
            path = root / f"{name}.csv"
            data = frame.to_csv(index=False, lineterminator="\n").encode()
            if not path.exists():
                path.write_bytes(data)
            if path.read_bytes() != data:
                raise ValueError(f"{name} input changed")
            for seed in ([1091] if task["split"] == "time"
                         else [1091, 1092]):
                cfg = dict(task=task, seed=seed, brief=BRIEFS[name], folds=3, max_fits=12,
                           margin=0., min_units=8, time_block=7)
                jobs[f"{name}-{seed}"] = dict(csv=sha(path), cfg=cfg, source=source)
    if len(jobs) != 16:
        raise ValueError("Incomplete panel")
    ch.seal(root / "design.json", dict(original=sha(ORIGINAL), jobs=jobs))


def parallel(root, workers, fn):
    design = read(root / "design.json")
    ch.verify(ORIGINAL, design["original"])

    def one(name):
        item = design["jobs"][name]
        try:
            fn(root / "runs" / name, item)
            print(name, "complete", flush=True)
        except Exception as exc:
            print(name, type(exc).__name__, str(exc)[:300], flush=True)
            return name

    with ThreadPoolExecutor(max_workers=workers) as pool:
        failures = list(filter(None, pool.map(one, design["jobs"])))
    if failures:
        raise ValueError(f"Review incomplete panels {failures}")


def controls(root, workers):
    if not (root / "design.json").exists():
        prepare(root)
    masks = [p for p in (root / "raw").glob("*") if p.is_file()]

    def train(path, item):
        if path.exists():
            ch.Run(path).result(ch.CONTROL)
            return
        cfg = item["cfg"]
        source = ch.verify(root / f"{cfg['task']['name']}.csv", item["csv"])
        ch.start(path, source, cfg, ORIGINAL, "Standalone word model or nonlinear forest", hide=masks)
    parallel(root, workers, train)
    ch.seal(root / "controls.json", {p.parent.parent.parent.name: sha(p)
                                     for p in (root / "runs").glob("*/arms/control/result.json")})


def research(root, workers):
    originals = read(root / "controls.json")

    def inspect(path, item):
        ch.verify(path / "arms/control/result.json", originals[path.name])
        with ch.lock(path):
            run = ch.Run(path)
            run.research()
            if run.task.time:
                run.research(brief=item["cfg"]["brief"].replace(" and weather", "").replace("weather and ", ""))
    parallel(root, workers, inspect)


ALTERNATIVE = HERE / "alternative.py"


def proposals(path, task):
    paper = "https://aclanthology.org/P12-2018/"
    plan = read(path / ("refined.json" if task.time else "research.json"))["report"]
    evidence = plan["research"]
    if plan["development"]["blockers"]:
        raise ValueError(f"{path.name} requires review of development blockers")
    if task.text:
        return [
            dict(name="log_ratio", origin="paper", source=paper,
                 idea="Fold-only smoothed log counts can separate class-specific phrases in sparse reviews or spam."),
            dict(name="mixed_text", recipe="text_word_char", origin="data",
                 idea="Word plus character features may retain spelling variants and punctuation."),
        ]
    classic = next(p for p in evidence["papers"] if p["id"] == "tabular-trees")
    boosted = dict(name="boost", recipe="hist_ordinal", origin="paper", source=classic["url"],
                   idea="Sequential tree corrections may capture thresholds missed by randomized partitions.")
    if task.time:
        path = next(p for p in evidence["solution_paths"] if p["contest"] == "power-laws-cold-start")
        return [dict(name="profile", origin="competition", source=path["url"],
                     idea="Adapt calendar conditioning to hourly demand with pooled ridge interactions."), boosted]
    return [dict(name="kernel", origin="independent",
                 idea="Smooth local similarity on small continuous inputs can replace tree boundaries."), boosted]


def compete(root, workers):
    jobs = read(root / "design.json")["jobs"]
    file = root / "proposals.json"
    if not file.exists():
        configs = {k: proposals(root / "runs" / k, ch.task_from(v["cfg"])) for k, v in jobs.items()}
        ch.seal(file, dict(alternative=sha(ALTERNATIVE), jobs=configs))
    plan = read(file)
    ch.verify(ALTERNATIVE, plan["alternative"])

    def train(path, item):
        with ch.lock(path):
            run = ch.Run(path)
            for spec in plan["jobs"][path.name]:
                if spec["name"] in run.entries():
                    run.result(spec["name"])
                    continue
                try:
                    run.fit(**spec, script=None if "recipe" in spec else ALTERNATIVE)
                except Exception:
                    if run.result(spec["name"])["status"] != "failed":
                        raise
                    print(path.name, spec["name"], "failed", flush=True)
    parallel(root, workers, train)


def decide(root, workers):
    def select(path, item):
        with ch.lock(path):
            run = ch.Run(path)
            if set(run.entries()) != {"control", *[s["name"] for s in read(root / "proposals.json")["jobs"][path.name]]}:
                raise ValueError("Incomplete proposals")
            run.decide()

    parallel(root, workers, select)
    ch.seal(root / "decisions.json", {p.parent.name: sha(p) for p in (root / "runs").glob("*/decision.json")})


def audit(root, workers):
    frozen = read(root / "decisions.json")
    jobs = read(root / "design.json")["jobs"]
    for key in jobs:
        ch.verify(root / "runs" / key / "decision.json", frozen[key])

    def evaluate(path, item):
        with ch.lock(path):
            ch.Run(path).audit()
    parallel(root, workers, evaluate)
    panels = {}
    for key, spec in jobs.items():
        path = root / "runs" / key
        run = ch.Run(path)
        outcome = run.choice()
        report = read(run.report)
        proposal = run.nominate()
        arms = {}
        for name in run.entries():
            row = run.result(name)
            arms[name] = {k: row[k] for k in ("scores", "recipe", "oof", "script", "model", "seconds", "status",
                                               "origin", "fit_charge", "source", "error") if k in row}
        panels[key] = dict(csv=spec["csv"], metric=report["metric"], split=run.task.split, rows=run.run["rows"],
                           arms=arms, screen=proposal["development"], finalist=outcome["finalist"],
                           selected=outcome["selected"], reason=outcome["reason"], confirmation=outcome.get("evidence"),
                           audit={k: report[k] for k in ("control", "selected_score", "gain", "predictions")})
    ch.seal(root / "results.json", dict(study="C109", original=sha(ORIGINAL), alternative=sha(ALTERNATIVE),
                                       isolation="macos" if ch.sys.platform == "darwin" else "linux", panels=panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    actions = {fn.__name__: fn for fn in (controls, research, compete, decide, audit)}
    parser.add_argument("phase", choices=actions)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    actions[args.phase](args.root.resolve(), args.workers)
