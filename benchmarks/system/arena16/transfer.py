"""Independent operator transfer after reading the six authored entries. Freeze, then grade once."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import warnings

import numpy as np
from threadpoolctl import threadpool_limits

from .data import HOME, SOURCES, SEEDS, prepare
from .study import grade, save
from ml_system.arena.decision import run, Bank
from ml_system.arena.discovery import start, signature
from ml_system.arena.models import Recipe, Fold
from ml_system.arena.discovery import masked

TASKS = json.loads((HOME/"transfer.json").read_text())


def trial(job):
    raw, root, name, seed = job
    SOURCES.update(TASKS)
    with threadpool_limits(1), warnings.catch_warnings(record=True) as issues:
        d, domain = prepare(raw, name, seed)
        period = 10 if name == "lynx" else 12
        s = start(d, domain, family=name, specialist=True, period=period)
        bank = Bank(d, s)
        base = {**s, "menu": {k: v for k, v in s["menu"].items() if k != "transfer-specialist"}}
        bank.state = base
        old, p = run(bank, trials=5)
        bank.state = s
        current, q = run(bank, trials=5)
        if current["trials"][-1]["id"] != "transfer-specialist":
            raise ValueError(f"{name} specialist not tested")
        z = {"original": p["selected"], "guarded": q["selected"], "strong": p["strong"],
             "specialist": q["transfer-specialist"]}
        outputs = {k: v[-len(d.audit):] for k, v in z.items()}
        again = Fold(masked(d, d.search), d.search, d.audit, domain, period).predict(Recipe("specialist"))
        np.testing.assert_allclose(again, outputs["specialist"], rtol=1e-7, atol=1e-8)
        row = dict(name=name, seed=seed, domain=domain, rows=len(d.x), metric=d.spec.measure, data=d.fingerprint,
                   predictions={k: signature(a) for k, a in outputs.items()},
                   exact={k: sha256(a.astype("<f8").tobytes()).hexdigest() for k, a in outputs.items()},
                   choices=dict(original=old["chosen"], guarded=current["chosen"], strong=current["strong"]),
                   trials=[len(old["trials"]), len(current["trials"])], operator=current["trials"][-1],
                   warnings=sorted(set(w.category.__name__ for w in issues)))
        with (root/f"{name}-{seed}.npz").open("xb") as f:
            np.savez_compressed(f, **outputs)
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--grade")
    a = parser.parse_args()
    a.root.mkdir(exist_ok=True)
    file = a.root/"freeze.json"
    SOURCES.update(TASKS)
    if a.grade:
        if sha256(file.read_bytes()).hexdigest() != a.grade:
            raise ValueError("Unexpected transfer receipt")
        save(a.root/"scores.json", [grade(a.raw, a.root, r) for r in json.loads(file.read_text())])
        return
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(trial, [(a.raw, a.root, n, seed) for n, item in TASKS.items()
                                     for seed in (SEEDS[:1] if item["domain"] == "forecast" else SEEDS)]))
    save(file, rows)
    print(sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
