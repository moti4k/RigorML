"""Open TEST only after verifying the frozen scheduler decisions and selected checkpoints."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import process_time

import torch
from torch.nn import functional as F
from ml_system.auto import seal
from . import policy, collect
from ..fidelity import fit


def checkpoint(root, c, key, n):
    path = root / f"{c['name']}-{c['seed']}" / f"{key}-{n}.pt"
    if seal.sha(path) != c["curves"][key][str(n)]["weights"]:
        raise ValueError("Selected weights changed")
    return path


def grade(raw, root, expected):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fixed = seal.load(root / "selected.json", expected)
    curves = seal.load(root / "curves.json", fixed["curves"])
    if (
        policy.sources() != curves["sources"]
        or policy.freeze(curves)[0] != fixed["cases"]
    ):
        raise ValueError("Unpinned procedure")
    for c, rule in zip(curves["cases"], fixed["cases"], strict=True):
        for entries in rule["choices"].values():
            for e in entries.values():
                k, n = e["checkpoint"]
                if k:
                    checkpoint(root, c, k, n)
    out = []
    start = process_time()
    for c, rule in zip(curves["cases"], fixed["cases"], strict=True):
        name = c["name"]
        x0, l0, h0 = collect.read(raw, name, "TRAIN")
        x, labels1, h = collect.read(raw, name, "TEST", width=c["width"])
        labels = sorted(set(l0))
        if not set(labels1) <= set(labels):
            raise ValueError(f"{name}: unseen test class")
        y = torch.as_tensor([labels.index(s) for s in labels1])
        raw_set = set(h0)
        transformed = {v.tobytes() for v in x0.numpy()}
        remaining = torch.as_tensor(
            [
                a not in raw_set and b.tobytes() not in transformed
                for a, b in zip(h, x.numpy(), strict=True)
            ]
        )
        results = {}
        for cap, entries in rule["choices"].items():
            results[cap] = {}
            for p, entry in entries.items():
                k, n = entry["checkpoint"]
                if k:
                    state = torch.load(
                        checkpoint(root, c, k, n), map_location="cpu", weights_only=True
                    )
                    net = fit.Network(k.split("-")[0], c["width"], c["classes"])
                    net.load_state_dict(state["weights"])
                    net.eval()
                    with torch.no_grad():
                        logits = torch.cat([net(group) for group in x.split(128)])
                else:
                    logits = torch.zeros(len(labels1), len(labels))
                losses = F.cross_entropy(logits, y, reduction="none").double()
                if not torch.isfinite(losses).all():
                    raise ValueError("Nonfinite TEST loss")
                results[cap][p] = dict(
                    loss=float(losses.mean()),
                    clean=float(losses[remaining].mean()) if remaining.any() else None,
                    prediction_sha256=sha256(logits.numpy().tobytes()).hexdigest(),
                )
        out.append(
            dict(
                name=name,
                seed=c["seed"],
                rows=len(labels1),
                raw_overlap=sum(a in raw_set for a in h),
                transformed_overlap=sum(b.tobytes() in transformed for b in x.numpy()),
                removed=int((~remaining).sum()),
                results=results,
            )
        )
    return seal.save(
        root / "audit.json",
        dict(selected=expected, cases=out, audit_cpu=process_time() - start),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--expect", required=True)
    a = cli.parse_args()
    print(grade(a.raw, a.root, a.expect))
