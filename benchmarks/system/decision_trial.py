"""Freeze all alternatives, independently replay every export, then open the full panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ml_system import decision, solve, stability
from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.stability import freeze

from . import decision_ballot, decision_confirmation, decision_data, decision_validation


def study(root):
    fingerprint = read(root / "design.json")["protocol"]
    for module in (decision_data, decision_validation):
        if sha(module.SPEC) == fingerprint:
            return module
    raise ValueError("Unknown study")


def validate(root):
    builder = study(root)
    spec, design = read(builder.SPEC), read(root / "design.json")
    lock, inputs = read(root / "selection-lock.json"), read(root / "votes/inputs.json")
    panel, menus, ballots = [read(root / file) for file in ("panel.json", "menus.json", "votes.json")]
    if (design["builder"] != sha(Path(builder.__file__)) or design["protocol"] != sha(builder.SPEC)
            or lock["decisions"] != sha(Path(decision.__file__)) or lock["protocol"] != sha(builder.SPEC)
            or lock["ballot"] != sha(Path(decision_ballot.__file__)) or lock["panel"] != sha(root / "panel.json")
            or inputs["menus"] != sha(root / "menus.json") or inputs["lock"] != sha(root / "selection-lock.json")
            or inputs["model"] != spec["model"] or lock["implementation"] != stability.sources()):
        raise ValueError("Protocol or implementation drift")
    expected = {f"{c['name']}-{s}" for c in spec["cases"]
                for s in spec["seeds"][:1 if c["family"] == "time" else 2]}
    if builder is decision_validation:
        expected = {c["name"] for c in spec["cases"]}
        if lock["runner"] != sha(Path(decision_confirmation.__file__)):
            raise ValueError("Modified confirmation driver")
    if not all(set(m) == expected for m in (panel, menus, ballots, design["datasets"])):
        raise ValueError("Incomplete panel")
    for key in panel:
        folder = root / "runs" / key
        path = root / "menus" / f"{key}.json"
        frozen = folder / "run/frozen.json"
        if (len(ballots[key]) != 2 or sha(path) != menus[key] or sha(frozen) != panel[key]
                or read(frozen)["receipt_sha256"] != sha(folder / "run/comparison/receipt.json")
                or sha(folder / "contract.json") != design["datasets"][key][0]):
            raise ValueError("Run changed")
        for order, record in enumerate(ballots[key]):
            prompt, ids = decision_ballot.question(read(path), key, order)
            pos = record["response"]["choice"]
            if (record["prompt"] != digest(prompt) or type(pos) is not int or not 0 <= pos < len(ids)
                    or record["index"] != ids[pos]):
                raise ValueError("Invalid answer")
    return ballots


def freeze_all(root, workers):
    ballots = validate(root)
    builder = study(root)
    freeze(root / "grading-inputs.json", dict(
        votes=sha(root / "votes.json"), design=sha(root / "design.json"), sources=solve.sources(),
        evaluation=sha(Path(__file__)), menus=sha(root / "menus.json")))

    def lock(key):
        folder = root / "runs" / key
        name = read(folder / "contract.json")["task"]["name"]
        src = root / (name + ".csv")
        hide = {root / "raw", *root.glob("*.csv"), *(root / "runs").iterdir()} - {folder, src}
        run = folder / "run"
        if (run / "result.json").exists() and not (root / "locked.json").exists():
            raise ValueError("Premature grade")
        solve.run(folder / "contract.json", src, run, hide=hide, defer=True,
                  strategy="resampled" if builder is decision_validation else "transfer",
                  comparators=[a["index"] for a in ballots[key]])
        if (sha(run / "decision.json") != sha(root / "menus" / f"{key}.json")
                or read(run / "solution/receipt.json")["budget"] != read(run / "comparison/receipt.json")["budget"]):
            raise ValueError("Changed fits or development choices")
        print("verified", key, flush=True)
        return key, sha(run / "solve-lock.json")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        frozen = dict(pool.map(lock, ballots))
    freeze(root / "locked.json", dict(inputs=sha(root / "grading-inputs.json"), runs=frozen))


def finish(root):
    ballots = validate(root)
    builder = study(root)
    lock = read(root / "locked.json")
    inputs = read(root / "grading-inputs.json")
    if (lock["inputs"] != sha(root / "grading-inputs.json") or inputs["votes"] != sha(root / "votes.json")
            or inputs["evaluation"] != sha(Path(__file__)) or inputs["sources"] != solve.sources()
            or lock["runs"] != {k: sha(root / "runs" / k / "run/solve-lock.json") for k in ballots}):
        raise ValueError("Post-freeze change")
    results = {}
    for key in ballots:
        run = root / "runs" / key / "run"
        report = solve.grade(run)
        receipts = read(run / "solution/receipt.json")
        budget = receipts["budget"]
        if report["fits"] != 12 or budget["original"]["development"]["ok"] != 9:
            raise ValueError("Incorrect training budget")
        seconds = sum(budget[k][p]["seconds"] for k in ("original", "additional") for p in ("development", "refit"))
        if receipts["averaged"]:
            report["resampling"] = {k: v for k, v in receipts["averaged"].items() if k != "rule"}
        results[key] = dict(report, choices=receipts["choices"], model_sha256=receipts["model"],
                            outputs=receipts["outputs"], training_seconds=seconds,
                            model_bytes=(run / "solution/predictor.joblib").stat().st_size)
    freeze(root / "results.json", dict(protocol=sha(builder.SPEC), snapshot=sha(root / "locked.json"),
                                        inputs=inputs, cli=read(root / "votes/inputs.json"), panels=results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "grade"])
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    base = args.root.resolve()
    if args.action == "freeze":
        freeze_all(base, args.workers)
    else:
        finish(base)
