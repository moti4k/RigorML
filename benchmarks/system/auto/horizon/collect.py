"""Collect complete curves on TRAIN with measured CPU costs for each resumable block."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F
from ml_system.auto import seal
from ml_system.idea_memory import fingerprint
from ..fidelity import fit
from . import policy

FILES = json.loads((policy.HERE / "panel.json").read_bytes())


def download(raw):
    raw.mkdir(parents=True, exist_ok=True)
    for name, pin in FILES.items():
        dest = raw / (name + ".zip")
        if not dest.exists():
            if not name.isascii() or not name.isalnum():
                raise ValueError("Invalid archive ID")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-filesize",
                    "75000000",
                    "--max-time",
                    "90",
                    "https://www.timeseriesclassification.com/aeon-toolkit/"
                    + name
                    + ".zip",
                    "-o",
                    str(dest),
                ],
                check=True,
            )
        if seal.sha(dest) != pin:
            raise ValueError(f"{name} archive changed")


def read(raw, name, side, width=None):
    path = raw / (name + ".zip")
    if seal.sha(path) != FILES[name]:
        raise ValueError("Unpinned input")
    with ZipFile(path) as z:
        entry = z.getinfo(f"{name}_{side}.ts")
        if entry.file_size > 125_000_000:
            raise ValueError("Unexpected archive size")
        lines = z.read(entry).decode("utf-8-sig").splitlines()
    start = next(i for i, row in enumerate(lines) if row.strip().lower() == "@data")
    pairs = [
        s.rsplit(":", 1)
        for s in lines[start + 1 :]
        if s.strip() and not s.startswith("#")
    ]
    values = [np.array(s.split(","), dtype="<f8") for s, _ in pairs]
    labels = [s.strip() for _, s in pairs]
    raw_hash = [sha256(row.tobytes()).hexdigest() for row in values]
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError("Invalid features")
    lengths = {len(v) for v in values}
    width = width or min(128, max(lengths))
    if len(lengths) == 1 and min(128, max(lengths)) == width:
        x = fit.features(np.stack(values))
    else:

        def transform(row):
            a = torch.as_tensor(row, dtype=torch.float32)
            z = (a - a.mean()) / a.std(correction=0).clamp_min(1e-6)
            return F.adaptive_avg_pool1d(z[None, None], width)[0, 0]

        x = torch.stack([transform(v) for v in values])
    return x, labels, raw_hash


def setup(x, width, classes, recipe):
    kind, rate = recipe.split("-")
    model = fit.Network(kind, width, classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=fit.RATES[rate])
    if x is not None:
        model.load_state_dict(x["weights"])
        optimizer.load_state_dict(x["optimizer"])
        torch.set_rng_state(x["rng"])
    return model, optimizer


def train(root, name, recipe, seed, x, y, split, classes):
    begin = process_time()
    torch.manual_seed(seed)
    stream = torch.as_tensor(
        np.random.default_rng(seed).choice(split["full"], size=(max(policy.STEPS), 16))
    )
    model, optimizer = setup(None, x.shape[1], classes, recipe)
    stats = {}
    previous = None
    start = 0
    for step in policy.STEPS:
        if previous is not None:
            begin = process_time()
            state = torch.load(previous, weights_only=True, map_location="cpu")
            if (state["step"], state["seed"], state["recipe"], state["family"]) != (
                start,
                seed,
                recipe,
                name,
            ):
                raise ValueError("Resume mismatch")
            model, optimizer = setup(state, x.shape[1], classes, recipe)
            stream = state["stream"]
        a = process_time()
        model.train()
        for index in stream[start:step]:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[index]), y[index])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        b = process_time()
        model.eval()
        with torch.no_grad():
            loss = float(F.cross_entropy(model(x[split["check"]]), y[split["check"]]))
        if not np.isfinite(loss):
            raise ValueError("Invalid loss")
        d = process_time()
        previous = root / f"{recipe}-{step}.pt"
        torch.save(
            dict(
                step=step,
                recipe=recipe,
                seed=seed,
                family=name,
                weights=model.state_dict(),
                optimizer=optimizer.state_dict(),
                rng=torch.get_rng_state(),
                stream=stream,
            ),
            previous,
        )
        pin = seal.sha(previous)
        end = process_time()
        stats[str(step)] = dict(
            loss=loss,
            seconds=end - begin,
            init=a - begin,
            train=b - a,
            validate=d - b,
            save=end - d,
            weights=pin,
        )
        start = step
    return stats


def one(args):
    raw, out, name, seed = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Once per worker process outside the simulated budget, pay the import and kernel start-up.
    setup(None, 16, 2, "mlp-fast")
    start = process_time()
    folder = out / f"{name}-{seed}"
    folder.mkdir()
    x, labels, _ = read(raw, name, "TRAIN")
    classes, target = np.unique(labels, return_inverse=True)
    split = fit.split(x.numpy(), target)
    y = torch.as_tensor(target)
    split_hash = fingerprint(
        [FILES[name], split["full"].tolist(), split["check"].tolist()]
    )
    seconds = process_time() - start
    cases = {
        key: train(folder, name, key, seed, x, y, split, len(classes))
        for key in policy.trial_order(dict(name=name, seed=seed), fit.RECIPES)
    }
    print(name, seed, flush=True)
    return dict(
        name=name,
        seed=seed,
        split=split_hash,
        width=x.shape[1],
        classes=len(classes),
        check_classes=len(np.unique(target[split["check"]])),
        fit=len(split["full"]),
        check=len(split["check"]),
        setup=seconds,
        curves=cases,
    )


def parity(raw, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, labels, _ = read(raw, first["name"], "TRAIN")
    _, target = np.unique(labels, return_inverse=True)
    split = fit.split(x.numpy(), target)
    prior = fit.STEPS
    errors = []
    try:
        fit.STEPS = tuple(policy.STEPS)
        for key in fit.RECIPES:
            curve = fit.train(
                x,
                torch.as_tensor(target),
                split["full"],
                split["check"],
                first["seed"],
                key,
                None,
            )["curve"]
            errors.extend(
                abs(val["loss"] - first["curves"][key][n]["loss"])
                for n, val in curve.items()
            )
    finally:
        fit.STEPS = prior
    if max(errors) > 1e-6:
        raise ValueError("Uninterrupted and resumed fits disagree")
    return max(errors)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    if args.download:
        download(args.raw)
    stamp = policy.sources()
    args.out.mkdir(parents=True)
    keys = [(args.raw, args.out, name, s) for name in FILES for s in policy.SEEDS]
    with ProcessPoolExecutor(args.jobs) as pool:
        cases = list(pool.map(one, keys))
    delta = parity(args.raw, cases[0])
    if stamp != policy.sources():
        raise ValueError("Study changed during collection")
    print(
        seal.save(
            args.out / "curves.json",
            dict(
                sources=stamp,
                cases=cases,
                parity=delta,
                versions=dict(torch=str(torch.__version__), numpy=np.__version__),
            ),
        )
    )
