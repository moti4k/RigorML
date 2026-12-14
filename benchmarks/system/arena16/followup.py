"""Match follow-up scores to decisions, source code and pre-grade digests without running any entries."""
from hashlib import sha256
import json
import numpy as np

from .summary import compare, fingerprint, HOME


def sealed(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path.name} changed after freeze")
    return json.loads(path.read_text())


def additional():
    root = HOME/"extra"
    fixed = sealed(root/"matched.json", "d9f9195227e36f2af5701ab9c7297893c7f267705b134f48e8fdc2f3a4532f48")
    scores = json.loads((root/"matched-scores.json").read_text())
    sources = json.loads((HOME/"extension.json").read_text())
    rows = []
    for row, grade in zip(fixed, scores, strict=True):
        name = row["source"]
        entry = root/(row["task"]+".py.txt")
        if (grade["decision"] != fingerprint(row) or grade["name"] != name or
                row["original"] != sha256(entry.read_bytes()).hexdigest() or
                row["agent"]["source"] != fingerprint(entry.read_text())):
            raise ValueError("Authored model changed")
        weight = row["routing"]["challenger_weight"]
        chosen = row["arena"]["panel"]["chosen"]
        old = row["legacy"]
        old_name = "+".join(old["choices"][k] for k in old["selected"].split("+"))
        domain = sources[name]["domain"]
        choices = dict(panel=chosen, adaptive=row["arena"]["adaptive"]["chosen"], strong=row["arena"]["panel"]["strong"],
                       lab15=old_name, protected="codex" if weight == 0 else chosen if weight == 1 else "blend")
        rows.append(dict(name=name, seed=160, metric=row["metric"], scores=grade["scores"], choices=choices,
                         domain=domain, authored=row["agent"]["idea"], weight=weight, cost=row["costs"]))
    refs = [("panel", "codex"), ("panel", "lab15"), ("panel", "adaptive"), ("panel", "strong"),
            ("lab15", "codex"), ("protected", "codex")]
    return report(rows, refs, sources)


def transfer():
    root = HOME/"transfer"
    fixed = sealed(root/"freeze.json", "42cfc22d462abe8912d9412a002ee6d229230ca071a9b0f9f0fecf01531c204c")
    scores = json.loads((root/"scores.json").read_text())
    sources = json.loads((HOME/"transfer.json").read_text())
    rows = []
    for row, grade in zip(fixed, scores, strict=True):
        if (grade["freeze"] != fingerprint(row) or row["name"] != grade["name"] or grade["seed"] != row["seed"]
                or row["trials"] != [5, 5]):
            raise ValueError("Failed transfer comparison")
        rows.append(dict(name=row["name"], seed=row["seed"], metric=row["metric"], scores=grade["scores"],
                         choices=row["choices"], domain=row["domain"], mechanism=row["operator"]["mechanism"],
                         seconds=row["operator"]["seconds"], warnings=row["warnings"]))
    refs = [("guarded", "original"), ("specialist", "original"), ("guarded", "strong")]
    return report(rows, refs, sources)


def report(rows, refs, sources):
    names = {r["name"] for r in rows}
    if names != set(sources) or names.intersection(json.loads((HOME/'sources.json').read_text())) or not all(
            np.isfinite(v) and v >= 0 for r in rows for v in r["scores"].values()):
        raise ValueError("Wrong task or score")
    pairs = {a+"/"+b: compare([dict(row=r, loss=r["scores"]) for r in rows], a, b) for a, b in refs}
    return dict(rows=rows, tasks=len(names), splits=len(rows), comparisons=pairs)


if __name__ == "__main__":
    print(json.dumps({"extra": additional(), "transfer": transfer()}, indent=2, allow_nan=False))
