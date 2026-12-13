"""C95. Classify anonymized numeric tables using an existing local Codex login."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from ml_system import decision, stability, workflow
from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.stability import freeze

from .decision_data import SPEC


def question(table, key, order):
    options = table["options"]
    ids = list(range(len(options)))
    random.Random(f"C95-{key}-{order}").shuffle(ids)
    direction = "maximize" if table["higher"] else "minimize"
    train = [w["train"] for w in table["transfer"]]
    prompt = [
        f"Select ONE predictor to {direction} unseen {table['metric']}. No tools. Return only the option id.",
        "All use the same fitted models. Generalization is the only goal. Consider both improvement and stability.",
        f"Validation split={table['split']}, sizes={table['sizes']}, folds numbered from zero.",
        f"Base models in weight order: {table['recipes']}. All scores are out of fold.",
        "Each row gives id, integer weights (normalize by sum), transform, pooled score, fold scores,"
        f" then pooled scores for fold subsets {train}.",
        "Transform '-' means arithmetic average. T scales log probabilities after mixing."
        " F1 predicts positive above cut (default 0.50). log mixes in the metric's log space.",
    ]
    for pos, index in enumerate(ids):
        row = options[index]
        rule = row["rule"]
        method = ("log" if rule.get("log_space") else f"T={rule['temperature']}" if "temperature" in rule
                  else f"cut={rule['threshold']}" if "threshold" in rule else "-")
        values = " ".join(f"{v:.10g}" for v in (row["pooled"], *row["folds"], *row["train"]))
        prompt.append(f"{pos} {','.join(map(str, rule['parts']))} {method} {values}")
    return "\n".join(prompt), ids


def classify(prompt, size, model):
    schema = {"type": "object", "properties": {"choice": {"type": "integer", "enum": list(range(size))}},
              "required": ["choice"], "additionalProperties": False}
    with TemporaryDirectory() as temp:
        path = Path(temp)
        (path / "schema.json").write_text(json.dumps(schema))
        args = ["codex", "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
                "-s", "read-only", "-m", model, "-c", 'web_search="disabled"',
                "-c", 'model_reasoning_effort="low"', "--output-schema", str(path / "schema.json"),
                "--json", "-o", str(path / "vote.json"), "-"]
        start = perf_counter()
        run = subprocess.run(args, input=prompt, text=True, capture_output=True, cwd=temp, timeout=180)
        events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
        if run.returncode:
            raise RuntimeError([e.get("message", "")[:240] for e in events if e["type"] == "error"]
                               or f"CLI exit {run.returncode}")
        if any(e.get("item", {}).get("type") not in (None, "agent_message", "reasoning") for e in events):
            raise ValueError("This benchmark disallows actions during prediction")
        result = read(path / "vote.json")
        usage = next((e.get("usage") for e in events if e["type"] == "turn.completed"), None)
        if set(result) != {"choice"} or type(result["choice"]) is not int or result["choice"] not in range(size):
            raise ValueError("Expected one integer option ID")
        return {"choice": result["choice"], "usage": usage, "seconds": perf_counter() - start}


def tables(root):
    panel = read(root / "panel.json")
    for key, fingerprint in panel.items():
        run = root / "runs" / key / "run"
        if sha(run / "frozen.json") != fingerprint:
            raise ValueError("Panel freeze changed")
        freeze(root / "menus" / f"{key}.json", decision.audit(run))
    freeze(root / "menus.json", {k: sha(root / "menus" / f"{k}.json") for k in panel})


def prepare(root):
    panel = read(root / "panel.json")
    if read(root / "design.json")["protocol"] != sha(SPEC):
        raise ValueError("Changed protocol")
    lock = dict(panel=sha(root / "panel.json"), decisions=sha(Path(decision.__file__)),
                protocol=sha(SPEC), ballot=sha(Path(__file__)), implementation=stability.sources())
    freeze(root / "selection-lock.json", lock)
    (root / "menus").mkdir(exist_ok=True)
    hide = [root / "raw", *root.glob("*.csv"), *[root / "runs" / k / "run/private" for k in panel]]
    workflow.isolation_mode("macos")
    prefix = workflow.sandbox_command(hide)
    probe = [p / "targets.parquet" if p.name == "private" else p for p in hide if p.name != "raw"]
    workflow.command(["-c", workflow.ISOLATION_PROBE, *probe], prefix=prefix)
    workflow.command(["-m", "benchmarks.system.decision_ballot", "_tables", root], prefix=prefix)


def votes(root, workers):
    model = read(SPEC)["model"]
    menus = read(root / "menus.json")
    directory = root / "votes"
    directory.mkdir(exist_ok=True)
    freeze(directory / "inputs.json", dict(model=model, cli=subprocess.check_output(
        ["codex", "--version"], text=True).strip(), menus=sha(root / "menus.json"),
        lock=sha(root / "selection-lock.json")))
    if read(root / "selection-lock.json")["ballot"] != sha(Path(__file__)):
        raise ValueError("Changed ballot implementation")

    def record(pair):
        key, order = pair
        source = root / "menus" / f"{key}.json"
        if sha(source) != menus[key]:
            raise ValueError("Menu changed")
        prompt, ids = question(read(source), key, order)
        output = directory / f"{key}-{order}.json"
        if not output.exists():
            if (root / "votes.json").exists():
                raise ValueError("Cannot replace a missing vote after freeze")
            response = classify(prompt, len(ids), model)
            freeze(output, dict(prompt=digest(prompt), response=response, index=ids[response["choice"]]))
        answer = read(output)
        if answer["prompt"] != digest(prompt) or answer["index"] != ids[answer["response"]["choice"]]:
            raise ValueError("Ballot mismatch")
        print(key, order, flush=True)
        return answer

    pairs = [(key, order) for order in range(2) for key in menus]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = dict(zip(pairs, pool.map(record, pairs), strict=True))
    freeze(root / "votes.json", {k: [answers[k, i] for i in range(2)] for k in menus})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "votes", "_tables"])
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    base = args.root.resolve()
    if args.action == "prepare":
        prepare(base)
    elif args.action == "_tables":
        tables(base)
    else:
        votes(base, args.workers)
