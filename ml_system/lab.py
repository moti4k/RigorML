"""Run a two-branch experiment. Development, confirmation and final grading have separate receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from . import challenge, challenge_policy as policy, lab_agents as agents, lab_policy as coord
from .challenge import CONTROL, Run, lock, seal, verify
from .fit_budget import sha
from .lab_models import extras
from .recipes import compatible
from .sealed import read
from .task import feature_frame, score

BASE = {"depth": 5, "queries": [], "skill": {}, "lessons": [], "instability": .5,
        "components": 3, "extend": [], "priorities": ["knowledge", "skill", "coordination"]}
IMPLEMENTATION = ("challenge.py", "challenge_policy.py", "challenge_worker.py", "diagnose.py", "resampled.py",
                  "lab_models.py", "lab_transfer.py", "lab_agents.py", "lab_policy.py", "lab.py", "task.py", "recipes.py",
                  "runner.py", "workflow.py", "discovery.py", "specialists.py", "semantic.py", "semantic_catalog.py", "semantic_terms.py",
                  "code_analogies.py", "semantic_dense.py", "readall.py", "reflect.py", "campaign/notebooks.py", "campaign/expanded.py")


def snapshot(retrieval=True, exclude=()):
    catalog, notebook_index = None, {}
    if retrieval:
        from .semantic_terms import words
        words("preflight")  # Check the tokenizer and its compiled dependencies before charging the control.
        from .semantic_catalog import allowed_rows, exclusion_keys
        from .campaign.ideas import CATALOG
        catalog = agents.digest(allowed_rows(exclusion_keys(exclude)))
        if not exclude:
            notebook_index = {p: sha(CATALOG.parent / p) for p in ("notebooks-c84.json", "notebooks-c110.json")}
    return dict(catalog=catalog, notebooks=notebook_index,
                files={p: sha(Path(__file__).parent / p) for p in IMPLEMENTATION},
                packages={p: version(p) for p in ("scikit-learn", "numpy", "pandas", "joblib", "pyarrow", "scipy", "nltk")})


def checkpoints(neural):
    result = {}
    if neural:
        for role in ("encoder", "reranker"):
            if not neural.get(role):
                continue
            folder = Path(neural[role])
            if not folder.is_dir():
                raise ValueError("Missing local model directory")
            result[role] = {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()
                            and p.suffix in (".json", ".model", ".bin", ".safetensors")}
    return result


def begin(root, csv, cfg, *, family, purpose="production", mode="strict", route="auto",
          engine="offline", models=None, control=None, rules=None, image=False, hide=(), history=(), neural=None,
          branches="both", retrieval=True, transfer=False, full_reader=False, analogy=False, studies=()):
    if (models or {}).get("rescue") and engine not in ("codex", "author"):
        raise ValueError("A hosted rescue model requires an explicit hosted engine")
    if branches not in ("both", "a", "b"):
        raise ValueError("Invalid proposal branches")
    retrieval = retrieval and branches != "a"
    if full_reader and (not retrieval or neural or engine not in ("codex","author")):
        raise ValueError("Full review requires a hosted research branch without an encoder")
    if analogy and (branches=="b" or engine not in ("codex","author")):
        raise ValueError("An analogy requires a hosted independent branch")
    past = []
    if studies:
        if not retrieval or engine not in ("codex","author") or cfg.get("exclude"):
            raise ValueError("Use reviewed studies only on open development tasks with a hosted research branch")
        from .reflect import lessons, replay
        for path in studies:
            state = replay(path)
            cards = lessons(state,family)
            if cards:
                past.append(dict(head=state["head"],lessons=cards))
    if transfer and not retrieval:
        raise ValueError("Mechanism transfer requires branch B and retrieval")
    if not retrieval and (neural or history or (rules and rules != BASE)):
        raise ValueError("Disable external policy, history and neural search without retrieval")
    if engine == "author" and mode == "phases":
        raise ValueError("Authored scripts require OS isolation and review")
    if purpose not in ("contest", "production") or not isinstance(family, str) or not family.strip():
        raise ValueError("Set a nonempty source family and purpose")
    budget = cfg.get("max_fits", policy.DEFAULTS["max_fits"]) // (cfg.get("folds", 3)+1)
    if not 3 <= budget <= 12:
        raise ValueError("Reserve a control and both first tests. Allow 3 to 12 complete trials.")
    policy_version = {**BASE, **(rules or {})}
    if cfg.get("exclude") and (history or policy_version != BASE):
        raise ValueError("Disable cross-run learning on excluded benchmarks")
    baseline = None if control else ("text_word_only" if cfg["task"].get("text") else "linear_onehot")
    if neural:
        # Keep local paths out of both proposer contexts and hash the actual model bytes.
        neural = {k: str(Path(v).resolve()) if k in {"encoder", "reranker"} and v else v
                  for k, v in neural.items()}
    settings = dict(analogy=analogy, studies=past, full_reader=full_reader, neural=neural, checkpoints=checkpoints(neural), family=family.strip().casefold(), purpose=purpose, route=route, engine=engine,
                    models=models or {}, image=image, rules=policy_version, history=list(history),
                    branches=branches, retrieval=retrieval, transfer=transfer, version=agents.digest(policy_version),
                    snapshot=snapshot(retrieval, cfg.get("exclude", [])))
    challenge.start(root, csv, cfg, control, "Protected original model or fixed additive control.",
                    mode=mode, hide=hide, control_recipe=baseline, lab=settings)


def prepare(run):
    meta = run.run["lab"]
    dev = run.data("dev")
    task = run.task
    x = feature_frame(dev, task)
    choices = [*compatible(task, x, include_paired=True), *extras(task, x, include_transfer=False)]
    options = {r.name: r for r in choices if r.name != run.result(CONTROL)["recipe"]}
    if not options:
        raise ValueError("No compatible challenger")
    transfer = None
    if meta["transfer"]:
        from .lab_transfer import eligible
        transfer = eligible(task, x)
    path = run.root / "packets.json"
    if not path.exists():
        from .discovery import analyze
        if checkpoints(meta["neural"]) != meta["checkpoints"]:
            raise ValueError("Changed retrieval checkpoint")
        cols = list(dict.fromkeys([*x, task.target, *filter(None, [task.group, task.time])]))
        profile = analyze(dev.loc[:, cols], target=task.target, metric=task.metric,
                          task="classification" if task.classification else "regression",
                          group=task.group, time=task.time, seed=run.cfg["seed"])
        profile.update(family=meta["family"], time=task.time, group=task.group,
                       budget=run.cfg["max_fits"], version=meta["version"])
        if task.text or meta["image"]:
            profile["traits"].append("text-input" if task.text else "image-input")
        packets = agents.packets(run.cfg["brief"], profile, options, meta["rules"], run.cfg["exclude"],
                                 route_mode=meta["route"], history=meta["history"],
                                 with_code=meta["engine"] in ("codex", "author"), neural=meta["neural"],
                                 branches=meta["branches"], retrieval=meta["retrieval"], transfer=transfer,
                                 full_reader=meta["full_reader"], reader_model=meta["models"].get("b"))
        if meta["analogy"]:
            packets["a"]["analogy"] = True
        if meta["studies"]:
            packets["b"]["prior_studies"] = meta["studies"]
        if meta["engine"] == "author":
            for packet in packets.values():
                packet["inputs"] = {str(c): str(x[c].dtype) for c in x}
        seal(path, dict(run=run.id, profile=profile, packets=packets))
    blob = read(path)
    if blob["run"] != run.id:
        raise ValueError("Proposal packets have a different contract")
    if transfer and transfer.recipe.name in blob["packets"]["b"]["options"]:
        options[transfer.recipe.name] = transfer.recipe
    return options, blob


def active(meta):
    return ["a", "b"] if meta.get("branches", "both") == "both" else [meta["branches"]]


def freeze(run, options, blob):
    meta = run.run["lab"]
    paths = {k: run.root / f"proposal-{k}.json" for k in active(meta)}
    def work(k):
        packet = blob["packets"][k]
        if not paths[k].exists():
            if meta["engine"] == "author":
                proposal = agents.author(packet, k, model=meta["models"].get(k))
            else:
                proposal = agents.propose(packet, k, {r: options[r] for r in packet["options"]}, engine=meta["engine"], model=meta["models"].get(k))
            seal(paths[k], proposal)
        result = read(paths[k])
        if meta["engine"] == "author":
            entry = run.root / f"draft-{k}.py"
            if not entry.exists() and not (run.root / "frozen.json").exists():
                with entry.open("x", encoding="utf-8") as handle:
                    handle.write(result["code"])
            verify(entry, result["script"])
            if result["recipe"] != "custom-" + result["script"]:
                raise ValueError("Draft fingerprint mismatch")
        elif result["recipe"] not in options:
            raise ValueError("Recipe unavailable")
        if result["packet"] != agents.digest(packet) or result["branch"] != k:
            raise ValueError("Wrong or stale proposal")
        return result

    # Both processes have to finish before the first score is transmitted to the coordinator.
    with ThreadPoolExecutor(max_workers=2) as pool:
        proposals = dict(zip(paths, pool.map(work, paths), strict=True))
    frozen = dict(run=run.id, context=agents.digest(blob), proposals=proposals,
                  queue=coord.initial(proposals))
    bind(run.root / "frozen.json", frozen)
    return frozen


def bind(path, receipt):
    if not path.exists():
        seal(path, receipt)
    if read(path) != receipt:
        raise ValueError(f"Stale or changed receipt {path.name}")


def reconsider(run, options, remaining, step):
    """One optional fresh-context call before the first adaptive test on a plateau."""
    model = run.run["lab"]["models"].get("rescue")
    if not model or not step or max(step["utility"].values(), default=0) > run.cfg["margin"]:
        return step
    receipt = run.root / "rescue-request.json"
    if receipt.exists():
        # A previous call may have spent its inference budget even if the answer was lost.
        return dict(step, rescue={"status": "interrupted", "request": sha(receipt)})
    _, _, _, scores = coord.development(run)
    packet = dict(brief=run.cfg["brief"], metric=run.task.metric, higher=run.task.higher,
                  split=run.task.split, scores=[dict(recipe=run.attempt(n)["recipe"] or "custom",
                                                    pooled=v["pooled"], folds=v["folds"]) for n, v in scores.items()],
                  options={key: options[key].hypothesis for key in sorted(remaining)})
    seal(receipt, dict(run=run.id, packet=agents.digest(packet), model=model))
    try:
        answer, usage = agents.codex(
            packet, "The development search has stalled. Pick one untested option with a different "
                    "inductive bias. Give the mechanism and a falsifier. Use development scores only.",
            ("recipe", "hypothesis", "falsifier"), model=model)
        if answer["recipe"] not in remaining:
            raise ValueError("Unknown rescue recipe")
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        return dict(step, rescue=dict(status="fallback", error=type(error).__name__, request=sha(receipt)))
    return dict(step, recipe=answer["recipe"], authors=["rescue"], alternative=step["recipe"],
                rescue=dict(status="used", answer=answer, usage=usage, request=sha(receipt)))


def develop(run, options, frozen):
    rules = run.run["lab"]["rules"]
    budget = run.cfg["max_fits"] // (run.cfg["folds"]+1)
    for name in run.entries():
        directory = run.arms / name
        if not (directory / "result.json").exists():
            seal(directory / "result.json", dict(status="interrupted", attempt=sha(directory / "attempt.json")))
        run.result(name)
    for index in range(1, budget):
        name = f"trial{index}"
        path = run.root / f"{name}.json"
        if path.exists():
            record = read(path)
            verify(run.root / "frozen.json", record["frozen"])
            step = record["step"]
        else:
            remaining = set(options) - {run.attempt(n)["recipe"] for n in run.entries()}
            step = (frozen["queue"][index-1] if index <= len(frozen["queue"])
                    else coord.adapt(run, remaining, rules))
            if index == len(frozen["queue"]) + 1:
                step = reconsider(run, options, remaining, step)
            if not step:
                break
            seal(path, dict(step=step, frozen=sha(run.root / "frozen.json")))
        if "rescue" in step:
            verify(run.root / "rescue-request.json", step["rescue"]["request"])
        recipe = step["recipe"]
        if name in run.entries():
            trial = run.attempt(name)
            actual = trial["recipe"] or "custom-" + trial["script"]
            if actual != recipe:
                raise ValueError("Changed trial")
            continue
        proposal = next((p for p in frozen["proposals"].values() if p["recipe"] == recipe), {})
        source = proposal.get("source")
        script = None
        if proposal.get("script"):
            script = verify(run.root / f"draft-{proposal['branch']}.py", proposal["script"])
        idea = proposal["hypothesis"] if script else options[recipe].hypothesis
        try:
            run.fit(name, "prior" if source else "independent", idea, script=script,
                    recipe=None if script else recipe, source=source)
        except Exception:
            if not (run.arms / name / "result.json").exists():
                raise
            if run.result(name)["status"] != "failed":
                raise
    expected = {CONTROL, *(f"trial{i}" for i in range(1, len(run.entries())))}
    if set(run.entries()) != expected:
        raise ValueError("Unexpected arm outside the lab queue")
    slate = coord.shortlist(run, rules, run.run["lab"]["purpose"])
    slate["ledger"] = {p.name: sha(p) for p in [run.root / "frozen.json", *sorted(run.root.glob("trial*.json"))]}
    bind(run.shortlist, slate)
    return slate


def forecast(run, frame, role, selected):
    original = run.worker(CONTROL, frame)
    mask = run.fallback_mask(frame, role)
    cache = {CONTROL: original}
    for key in selected.split("+"):
        if key not in cache:
            cache[key] = run.worker(key, frame)
    pred = coord.mix(cache, selected)
    pred[mask] = original[mask]
    return original, pred, int(mask.sum())


def held(run, role, selected):
    frame = run.data(role)
    path = run.root / f"{role}.npz"
    y = run.task.target_values(frame)
    if run.labels is not None and not np.isin(y, run.labels).all():
        raise ValueError("Unseen outcome in held data")
    if not path.exists():
        control, pred, _ = forecast(run, frame, role, selected)
        with tempfile.TemporaryDirectory(dir=run.root) as tmp:
            archive = Path(tmp) / "outputs.npz"
            np.savez_compressed(archive, control=control, candidate=pred, selected=selected, run=run.id)
            archive.replace(path)
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["selected"]) != selected or str(archive["run"]) != run.id:
            raise ValueError("Prediction lineage mismatch")
        original, pred = (policy.check(archive[k], len(y), run.labels) for k in ("control", "candidate"))
    if role == "confirm":
        result = policy.confirm(run.cfg, frame, run.labels, original, pred)
    else:
        a, b = [score(run.task, y, p, run.labels) for p in (original, pred)]
        result = dict(control=a, score=b, gain=(b-a)*(1 if run.task.higher else -1))
    return dict(**result, predictions=sha(path), rows=len(y), fallback_rows=int(run.fallback_mask(frame, role).sum()))


def finish(run, slate, *, verify_only=False):
    if verify_only and not run.report.exists():
        raise ValueError("No audit to verify")
    if run.decision.exists():
        saved = read(run.decision)
        verify(run.shortlist, saved["slate"])
        if "predictions" in saved["confirmation"]:
            verify(run.root / "confirm.npz", saved["confirmation"]["predictions"])
    if slate["finalist"] == CONTROL:
        details = dict(reason="no_development_winner")
    elif run.decision.exists() and saved["confirmation"]["reason"] == "confirmation_failed":
        details = saved["confirmation"]
    else:
        try:
            details = held(run, "confirm", slate["finalist"])
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if run.decision.exists():
                raise
            details = dict(reason="confirmation_failed", error=type(exc).__name__)
    decision = coord.choose(slate, details)
    bind(run.decision, dict(**decision, confirmation=details, slate=sha(run.shortlist)))
    if run.report.exists():
        verify(run.root / "audit.npz", read(run.report)["predictions"])
    result = held(run, "audit", decision["selected"])
    report = dict(**decision, **result, decision=sha(run.decision), run=run.id,
                  metric=run.task.metric, family=run.run["lab"]["family"], isolation=run.run["isolation"],
                  fits_charged=sum(run.attempt(n)["fit_charge"] for n in run.entries()),
                  failed=[n for n in run.entries() if run.result(n)["status"] != "ok"])
    bind(run.report, report)
    return report


def resume(root, stop="audit", *, reviewed=None):
    run = Run(root)
    with lock(run.root):
        meta = run.run.get("lab")
        if not meta or meta["snapshot"] != snapshot(meta["retrieval"], run.cfg["exclude"]):
            raise ValueError("Resume in the identical Lab checkout and environment")
        inputs = ["packets.json", *(f"proposal-{k}.json" for k in active(meta))]
        if stop == "verify":
            for name in (*inputs, "frozen.json",
                         "shortlist.json", "decision.json", "audit.json"):
                if not (run.root / name).is_file():
                    raise ValueError("Incomplete run")
        if run.shortlist.exists():
            existing = read(run.shortlist)
            if existing["run"] != run.id or existing["receipts"] != run.receipts():
                raise ValueError("Untrusted selection artifacts")
            for filename, expected in existing["ledger"].items():
                verify(run.root / filename, expected)
            for k in inputs:
                if not (run.root / k).is_file():
                    raise ValueError("Cannot regenerate sealed proposals")
        options, blob = prepare(run)
        if stop == "packets":
            return {"run": run.id, "packets": str(run.root / "packets.json")}
        frozen = freeze(run, options, blob)
        if run.run["lab"]["engine"] == "author":
            approval = run.root / "review.json"
            expected = sha(run.root / "frozen.json")
            if not approval.exists() and reviewed != expected:
                if run.shortlist.exists():
                    raise ValueError("Missing original code review")
                return dict(status="review_required", drafts=[f"draft-{k}.py" for k in active(meta)], sha256=expected)
            bind(approval, dict(approved=expected))
        slate = develop(run, options, frozen)
        if stop == "development":
            return slate
        return finish(run, slate, verify_only=stop == "verify")


def predict(root, csv, output, backup=False):
    report = resume(root, "verify")
    run = Run(root)
    key = CONTROL if backup else report["selected"]
    frame = pd.read_csv(csv)
    policy.clock_values(frame, run.cfg, serving=True)
    _, pred, count = forecast(run, frame, "serve", key)
    if run.labels is None:
        result = pd.DataFrame({run.task.target: pred})
    else:
        result = pd.DataFrame(pred, columns=[f"probability_{v}" for v in run.labels])
        result.insert(0, "prediction", run.labels[pred.argmax(axis=1)])
    result.to_csv(output, index=False, mode="x")
    return dict(selected=key, sha256=sha(Path(output)), rows=len(frame), fallback_rows=count)


def main():
    if sys.argv[1:2] == ["arena"]:
        from .arena.__main__ import main as launch
        argv = sys.argv
        try:
            sys.argv = [argv[0], *argv[2:]]
            return launch()
        finally:
            sys.argv = argv
    parser = argparse.ArgumentParser(description=__doc__, epilog="Use lab arena --help for paired model selection.")
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("run")
    start.add_argument("root", type=Path)
    start.add_argument("csv", type=Path)
    start.add_argument("config", type=Path)
    start.add_argument("--family", required=True)
    start.add_argument("--purpose", choices=["contest", "production"], default="production")
    start.add_argument("--branches", choices=["both", "a", "b"], default="both")
    start.add_argument("--no-retrieval", action="store_true", help="Disable the corpus, code lookup and learned priors")
    start.add_argument("--route", choices=["general", "static", "auto", "learned"], default="auto")
    start.add_argument("--engine", choices=["offline", "codex", "author"], default="offline")
    for k in ("a", "b"):
        start.add_argument("--model-" + k)
    start.add_argument("--analogy",action="store_true",help="Require a mechanistic analogy and refutation test from A")
    start.add_argument("--study",action="append",default=[],type=Path,help="Reviewed reflection ledger for B on an open development task")
    start.add_argument("--read-all", action="store_true", help="Ask branch B to review every eligible method in a fresh Codex session")
    start.add_argument("--transfer", action="store_true", help="Test source-backed experimental pipelines in B")
    start.add_argument("--rescue-model", help="One fresh hosted proposer if the first round stalls")
    start.add_argument("--encoder", type=Path)
    start.add_argument("--reranker", type=Path)
    start.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    start.add_argument("--control", type=Path)
    start.add_argument("--registry", type=Path)
    start.add_argument("--history", type=Path, help="Approved development comparisons for specialist selection")
    start.add_argument("--image", action="store_true")
    start.add_argument("--hide", action="append", type=Path, default=[])
    start.add_argument("--isolation", choices=["strict", "phases"], default="strict")
    again = sub.add_parser("resume")
    again.add_argument("root", type=Path)
    again.add_argument("--reviewed", help="SHA256 of frozen.json after reviewing both authored drafts")
    for cmd in (start, again):
        cmd.add_argument("--stop", choices=["packets", "development", "audit"], default="audit")
    check = sub.add_parser("verify")
    check.add_argument("root", type=Path)
    export = sub.add_parser("predict")
    export.add_argument("root", type=Path)
    export.add_argument("csv", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--backup", action="store_true")
    args = parser.parse_args()
    if args.action == "run":
        cfg = read(args.config)
        if args.reranker and not args.encoder:
            parser.error("--reranker requires --encoder")
        neural = dict(encoder=args.encoder, reranker=args.reranker, device=args.device) if args.encoder else None
        rules = None
        if args.registry and (args.no_retrieval or args.branches == "a"):
            parser.error("Use a fresh policy without retrieval")
        if args.registry:
            from .evolution import current
            rules = current(args.registry, cfg, args.family)
        begin(args.root, args.csv, cfg, family=args.family, purpose=args.purpose, mode=args.isolation,
              route=args.route, engine=args.engine, control=args.control, hide=args.hide, image=args.image,
              branches=args.branches, retrieval=not args.no_retrieval, transfer=args.transfer, full_reader=args.read_all,
              analogy=args.analogy, studies=args.study,
              rules=rules, neural=neural, history=read(args.history) if args.history else (), models={"a": args.model_a, "b": args.model_b, "rescue": args.rescue_model})
    result = (predict(args.root, args.csv, args.output, args.backup) if args.action == "predict"
              else resume(args.root, "verify" if args.action == "verify" else args.stop,
                          reviewed=getattr(args, "reviewed", None)))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
