"""One sealed comparison per split and scheduling rule. No refit when a forecast is reused."""

import json
from pathlib import Path
import sys
from time import monotonic

from ml_system.auto import memory, research
from ml_system.auto.seal import load, save, sha
from .recipes import FILES, TARGETS, ORDER, SEEDS, HERE, card


def entry(folder, name):
    return name, HERE / "recipes.py", folder / (name + ".csv")


def prepare(folder, study, name, seed, registry=None, arm="active"):
    inputs = folder / "source.csv"
    conf = card(name, seed, 2 if registry else 4)
    native = entry(folder, "native")
    start = research.start(
        study,
        inputs,
        conf,
        native,
        registry=registry,
        arm=arm,
        mode="offline" if registry else "blind",
        order=ORDER,
    )
    order = start["schedule"]["try_first"]
    entries = [native, *(entry(folder, k) for k in order)]
    ideas = {
        k: dict(
            strategy=k,
            change="Replace the linear rule with " + k,
            reject="Less than 0.5 percent relative log loss reduction on selection",
        )
        for k in order
    }
    freeze = research.develop(study, inputs, start["receipt"], entries, ideas)
    return [str(study), str(inputs), freeze["receipt"]]


def close_full(triple):
    root, data, receipt = triple
    folder = Path(data).parent
    entries = [entry(folder, k) for k in ["native", *ORDER]]
    return research.audit(Path(root), Path(data), receipt, entries)


def learn(fits, root):
    root.mkdir(mode=0o700, parents=True)
    records = []
    for name in FILES:
        if name in TARGETS:
            continue
        folder = fits / f"{name}-{SEEDS[0]}"
        study = root / name
        triple = prepare(folder, study, name, SEEDS[0])
        report = close_full(triple)
        records.append([str(study / "final.json"), report["report"]])
        print(name, report["selected"], flush=True)
    return save(root / "priors.json", records)


def freeze(fits, root, receipt):
    records = load(root / "priors.json", receipt)
    plan = dict(prior=receipt, checks={}, extra={}, manifest=sha(HERE / "data.json"))
    for seed in SEEDS:
        folders = {k: fits / f"{k}-{seed}" for k in TARGETS}
        cases = [
            memory.case(folder / "source.csv", card(k, seed, 2))
            for k, folder in folders.items()
        ]
        for method in ("local", "global"):
            base = root / f"{method}-{seed}"
            reg = base / "policies"
            first = memory.init(reg)
            second = memory.stage(
                reg, first["receipt"], cases, ORDER, records, local=method == "local"
            )
            pair = []
            for name, folder in folders.items():
                for arm in ("reference", "candidate"):
                    pair.append(
                        prepare(
                            folder,
                            base / name / arm,
                            name,
                            seed,
                            (reg, second["receipt"]),
                            arm,
                        )
                    )
            third = memory.lock(reg, second["receipt"], pair)
            plan["checks"][base.name] = dict(lock=third["receipt"], studies=pair)
            print("sealed", base.name, flush=True)
        for k, folder in folders.items():
            label = f"{k}-{seed}"
            plan["extra"][label] = prepare(folder, root / "extra" / label, k, seed)
    return save(root / "plan.json", plan)


def judge(fits, root, ticket):
    plan = load(root / "plan.json", ticket)
    if plan["manifest"] != sha(HERE / "data.json"):
        raise ValueError("Unexpected data")
    records = load(root / "priors.json", plan["prior"])
    rule = memory.policy(records)
    result = dict(
        schema="rigorml.history/1",
        locked=ticket,
        history=rule["history"],
        costs={},
        panels={},
        full={},
        inputs=plan["manifest"],
        code={
            f.name: sha(f)
            for f in (
                HERE / "recipes.py",
                HERE / "run.py",
                HERE / "cache.py",
                HERE / "PROTOCOL.md",
            )
        },
    )
    for key, check in plan["checks"].items():
        reg = root / key / "policies"
        decision = memory.judge(reg, check["lock"], check["studies"])
        result["panels"][key] = dict(receipt=decision["receipt"], **decision["last"])
    for label, triple in plan["extra"].items():
        outcome = close_full(triple)
        result["full"][label] = dict(
            selected=outcome["selected"], scores=outcome["scores"]
        )
    for k in FILES:
        for seed in SEEDS if k in TARGETS else SEEDS[:1]:
            label = f"{k}-{seed}"
            path = fits / label / "fits.json"
            result["costs"][label] = json.loads(path.read_bytes())["fits"]
    return save(root / "report.json", result)


if __name__ == "__main__":
    step, folder, root, *proof = sys.argv[1:]
    fn = {"learn": learn, "freeze": freeze, "judge": judge}[step]
    t = monotonic()
    key = fn(Path(folder).resolve(), Path(root).resolve(), *proof)
    print("seconds", round(monotonic() - t, 3))
    print(key)
