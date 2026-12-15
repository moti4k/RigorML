"""Paired, single-GPU Studio example. Select batch size without accessing audit scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import GroupShuffleSplit
import torch
from torch import nn

from ml_system.auto.seal import load, save, sha
from ml_system.studio import pilot, runtime

STEPS = 40
SEEDS = (181, 739, 1181)


def folds(seed):
    x, y = load_digits(return_X_y=True)
    groups = np.unique(x, axis=0, return_inverse=True)[1].reshape(-1)
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
    train, audit = next(split.split(x, groups=groups))
    split = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed+1)
    fit, check = next(split.split(x[train], groups=groups[train]))
    return x.astype("float32") / 16, y, train[fit], train[check], audit


def freeze(path, seed, goal):
    x, y, fit, check, audit = folds(seed)
    xx, yy = [torch.as_tensor(z, device="cuda") for z in (x[fit], y[fit])]
    val, target = [torch.as_tensor(z, device="cuda") for z in (x[check], y[check])]
    saved = {}

    def factory(batch, probing):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 10)).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
        loss = nn.CrossEntropyLoss()
        if not probing:
            saved["model"] = model

        def step(epoch):
            model.train()
            for ix in torch.randperm(len(xx), device="cuda").split(batch):
                optimizer.zero_grad(set_to_none=True)
                loss(model(xx[ix]), yy[ix]).backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                score = loss(model(val), target).item()
            if not probing:
                runtime.emit(epoch, "log_loss", score, stage="Validation")
            return score

        return step

    score, report = pilot.fit(factory, [32, 128, 512], steps=STEPS, seconds=120,
                              probe_steps=5, goal=goal, cuda=True)
    with torch.no_grad():
        logits = saved["model"](torch.as_tensor(x[audit], device="cuda")).cpu().numpy()
    path.mkdir()
    with (path / "logits.npy").open("xb") as f:
        np.save(f, logits)
    return save(path / "frozen.json", dict(seed=seed, goal=goal, validation=score, report=report,
                source=sha(__file__), pilot=sha(pilot.__file__), logits=sha(path / "logits.npy"),
                data=sha_array(x), audit=sha_array(audit), version=str(torch.__version__)))


def sha_array(a):
    from hashlib import sha256
    return sha256(a.tobytes()).hexdigest()


def assess(path, ticket):
    row = load(path / "frozen.json", ticket)
    x, y, _, _, audit = folds(row["seed"])
    if (row["source"] != sha(__file__) or row["pilot"] != sha(pilot.__file__)
            or row["logits"] != sha(path / "logits.npy") or row["data"] != sha_array(x)
            or row["audit"] != sha_array(audit)):
        raise ValueError("Frozen experiment changed")
    scores = torch.as_tensor(np.load(path / "logits.npy", allow_pickle=False))
    return dict(seed=row["seed"], goal=row["goal"], loss=nn.CrossEntropyLoss()(scores, torch.as_tensor(y[audit])).item(),
                **{k: row["report"][k] for k in ("batch", "pilot_seconds", "actual_seconds", "actual_vram_gib")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("goal", choices=("speed", "minimize"))
    args = parser.parse_args()
    print(json.dumps(dict(receipt=freeze(args.folder, args.seed, args.goal))))
