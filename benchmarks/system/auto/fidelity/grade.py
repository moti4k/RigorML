"""Evaluate only the locked choices on original TEST rows. Never import weights as Python code."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ml_system.auto.seal import load, save, sha
from . import fit, choose


def grade(raw, root, expected):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    selected = load(root / "selected.json", expected)
    curves = load(root / "curves.json", selected["curves"])
    if fit.source() != curves["source"] or sha(choose.__file__) != selected["code"]:
        raise ValueError("Unpinned procedure")
    results = []
    for model, decision in zip(curves["cases"], selected["cases"], strict=True):
        name, s = model["name"], model["seed"]
        if (decision["name"], decision["seed"]) != (name, s) or choose.decisions(
            model
        ) != decision["choices"]:
            raise ValueError("Choice mismatch")
        x0, _ = fit.read(raw, name, "TRAIN")
        x1, y1 = fit.read(raw, name, "TEST")
        # Flag exact overlaps. No removals or conditional substitutions.
        seen = {row.tobytes() for row in x0}
        overlap = sum(row.tobytes() in seen for row in x1)
        if not set(y1) <= set(model["classes"]):
            raise ValueError("Unseen class")
        y = torch.as_tensor(np.searchsorted(model["classes"], y1))
        x = fit.features(x1)
        scores = {}
        for policy, entry in decision["choices"].items():
            key = entry["selected"]
            path = root / f"{name}-{s}" / (key + ".pt")
            if sha(path) != model["curves"]["full"][key]["weights"]:
                raise ValueError("Different checkpoint")
            net = fit.Network(key.split("-")[0], model["width"], len(model["classes"]))
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            net.eval()
            with torch.no_grad():
                logits = torch.cat([net(batch) for batch in x.split(128)])
                loss = float(F.cross_entropy(logits, y))
                if not np.isfinite(loss):
                    raise ValueError("Invalid loss")
            scores[policy] = loss
        results.append(
            dict(name=name, seed=s, n=len(y), overlap=overlap, test_log_loss=scores)
        )
    return save(
        root / "audit.json", dict(choices=expected, code=sha(__file__), cases=results)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--expect", required=True)
    a = cli.parse_args()
    print(grade(a.raw, a.root, a.expect))
