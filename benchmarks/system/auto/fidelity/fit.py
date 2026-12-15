"""Collect complete training curves, without opening test labels. Optional CPU PyTorch experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import process_time
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn
from torch.nn import functional as F

from ml_system.auto.seal import save, sha

HERE = Path(__file__).parent
FILES = json.loads((HERE / "panel.json").read_bytes())
SEEDS = (3001, 3002)
RATES = {"slow": 0.0005, "fast": 0.004}
RECIPES = tuple(k + "-" + v for k in ("mlp", "conv", "gru", "lstm") for v in RATES)
STEPS = (4, 16, 64, 256)


def source():
    return dict(
        code=sha(__file__),
        panel=sha(HERE / "panel.json"),
        protocol=sha(HERE / "PROTOCOL.md"),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )


def read(raw, name, side):
    path = raw / (name + ".zip")
    if sha(path) != FILES[name]["sha256"]:
        raise ValueError(f"Different source {name}")
    with ZipFile(path) as z:
        entry = z.getinfo(f"{name}_{side}.txt")
        if entry.file_size > 100_000_000:
            raise ValueError(name)
        table = np.loadtxt(BytesIO(z.read(entry)))
    if not np.isfinite(table).all():
        raise ValueError("Nonfinite data")
    return table[:, 1:].copy(), table[:, 0].copy()


def features(x):
    xx = torch.as_tensor(x, dtype=torch.float32)
    xx = (xx - xx.mean(1, keepdim=True)) / xx.std(
        1, correction=0, keepdim=True
    ).clamp_min(1e-6)
    if xx.shape[1] > 128:
        xx = F.adaptive_avg_pool1d(xx[:, None], 128)[:, 0]
    return xx


def split(x, y):
    # All rows with identical input traces stay together at both data fractions.
    _, g = np.unique(x, axis=0, return_inverse=True)
    k = len(np.unique(y))
    options = StratifiedGroupKFold(4, shuffle=True, random_state=3000).split(x, y, g)
    valid = [(f, c) for f, c in options if len(np.unique(y[f])) == k]
    if not valid:
        raise ValueError("Cannot preserve training classes")
    fit, check = max(
        valid, key=lambda z: (len(np.unique(y[z[1]])), -abs(len(z[1]) - len(y) / 4))
    )
    rng = np.random.default_rng(3000)
    take = set()
    for cls in np.unique(y):
        group = np.unique(g[fit[y[fit] == cls]])
        take.update(rng.permutation(group)[: max(1, round(len(group) / 4))])
    few = fit[np.isin(g[fit], list(take))]
    if set(g[fit]) & set(g[check]) or set(y[few]) != set(y):
        raise ValueError("Invalid split")
    return dict(quarter=few, full=fit, check=check)


class Network(nn.Module):
    def __init__(self, kind, width, classes):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.core = nn.Sequential(
                nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, classes)
            )
        elif kind == "conv":
            self.core = nn.Sequential(
                nn.Conv1d(1, 16, 7, padding=3),
                nn.ReLU(),
                nn.Conv1d(16, 24, 5, padding=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(4),
                nn.Flatten(),
                nn.Linear(96, classes),
            )
        else:
            self.core = {"gru": nn.GRU, "lstm": nn.LSTM}[kind](1, 24, batch_first=True)
            self.final = nn.Linear(48, classes)

    def forward(self, x):
        if self.kind == "mlp":
            return self.core(x)
        if self.kind == "conv":
            return self.core(x[:, None])
        z, _ = self.core(x[:, :, None])
        return self.final(torch.cat((z.mean(1), z[:, -1]), 1))


def train(x, y, fit, check, seed, recipe, folder):
    torch.manual_seed(seed)
    kind, rate = recipe.split("-")
    model = Network(kind, x.shape[1], int(y.max()) + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=RATES[rate])
    rng = np.random.default_rng(seed)
    batches = torch.as_tensor(rng.choice(fit, size=(max(STEPS), 16)))
    curve = {}
    elapsed = 0.0
    start = process_time()
    for step, ix in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[ix]), y[ix])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in STEPS:
            elapsed += process_time() - start
            model.eval()
            with torch.no_grad():
                error = float(F.cross_entropy(model(x[check]), y[check]))
            if not np.isfinite(error):
                raise ValueError("Nonfinite curve")
            curve[str(step)] = dict(loss=error, cpu=elapsed)
            model.train()
            start = process_time()
    ref = None
    if folder:
        path = folder / (recipe + ".pt")
        torch.save(model.state_dict(), path)
        ref = sha(path)
    return dict(curve=curve, weights=ref)


def one(args):
    raw, root, name, seed = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = root / f"{name}-{seed}"
    folder.mkdir()
    rawx, rawy = read(raw, name, "TRAIN")
    classes, labels = np.unique(rawy, return_inverse=True)
    ids = split(rawx, labels)
    x, y = features(rawx), torch.as_tensor(labels)
    curves = {}
    for part in ("quarter", "full"):
        curves[part] = {}
        for recipe in np.random.default_rng(seed).permutation(RECIPES).tolist():
            curves[part][recipe] = train(
                x,
                y,
                ids[part],
                ids["check"],
                seed,
                recipe,
                folder if part == "full" else None,
            )
    print("sealed", name, seed, flush=True)
    return dict(
        name=name,
        seed=seed,
        classes=classes.tolist(),
        width=x.shape[1],
        check_classes=len(np.unique(labels[ids["check"]])),
        sizes={k: len(v) for k, v in ids.items()},
        split={
            k: sha256(v.astype("<i8").tobytes()).hexdigest() for k, v in ids.items()
        },
        curves=curves,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    if args.download:
        from ..archive30.fetch import download

        download(args.raw, FILES)
    stamp = source()
    args.root.mkdir(parents=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        cases = list(
            pool.map(one, [(args.raw, args.root, n, s) for n in FILES for s in SEEDS])
        )
    if stamp != source():
        raise ValueError("Implementation changed")
    print(save(args.root / "curves.json", dict(source=stamp, cases=cases)))
