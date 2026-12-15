"""Resumable multiclass training with momentum, shuffling and fit-only scaling."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from ml_system.studio import recovery


def encode(**values):
    buf = BytesIO()
    np.savez(buf, **values)
    return buf.getvalue()


def decode(payload):
    with np.load(BytesIO(payload), allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def dataset():
    x, y = load_digits(return_X_y=True)
    split = train_test_split(x, y, test_size=0.25, stratify=y, random_state=1237)
    spec = dict(
        seed=181,
        batch=64,
        rate=0.05,
        momentum=0.85,
        numpy=np.__version__,
        folds=[sha256(z.tobytes()).hexdigest() for z in split],
    )
    return split, spec, {"training": Path(__file__), "storage": Path(recovery.__file__)}


def train(split, cfg, pause=None):
    raw, query, y, target = split

    def prepare():
        mu = raw.mean(0)
        sigma = raw.std(0).clip(min=1)
        return encode(x=(raw - mu) / sigma, q=(query - mu) / sigma)

    def probability(x, w):
        logits = x @ w
        z = np.exp(logits - logits.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    def step(n, payload, job):
        batch = cfg["batch"]
        views = decode(job.cache("fit-standardized", prepare))
        x, q = views["x"], views["q"]
        rng = np.random.default_rng(cfg["seed"])
        if payload is None:
            weights = np.zeros((x.shape[1], 10))
            velocity = np.zeros_like(weights)
        else:
            state = decode(payload)
            weights, velocity = state["weights"], state["velocity"]
            rng.bit_generator.state = json.loads(str(state["rng"]))
        order = rng.permutation(len(y))
        for i in range(0, len(order), batch):
            subset = order[i : i + batch]
            residual = probability(x[subset], weights)
            residual[np.arange(len(subset)), y[subset]] -= 1
            velocity = cfg["momentum"] * velocity + x[subset].T @ residual / len(subset)
            weights -= cfg["rate"] * velocity
            if pause == n and i == batch:
                # The recovery test only kills its own child, after two partial updates.
                print("partial", n, flush=True)
                time.sleep(60)
        prediction = probability(q, weights)
        loss = -np.log(prediction[np.arange(len(q)), target]).mean()
        return encode(
            weights=weights,
            velocity=velocity,
            rng=json.dumps(rng.bit_generator.state),
            prediction=prediction,
        ), loss

    return step


def execute(root, registration, pause=None, until=None):
    split, cfg, files = dataset()
    with threadpool_limits(1):
        info = recovery.run(
            root,
            registration,
            cfg,
            files,
            train(split, cfg, pause),
            seconds=90,
            ram_gib=1,
            until=until,
        )
    with recovery.session(root, registration, cfg, files) as job:
        values = decode(job.read()[1])
        for name, value in values.items():
            info[name] = sha256(value.tobytes()).hexdigest()
    return info


if __name__ == "__main__":
    command, path, *args = sys.argv[1:]
    if command == "register":
        _, cfg, files = dataset()
        print(
            recovery.register(
                path,
                cfg,
                files,
                steps=12,
                metric="log_loss",
                state_bytes=80_000,
                cache_bytes=1_000_000,
            )
        )
    elif command == "train":
        print(
            json.dumps(
                execute(path, args[0], until=int(args[1]) if len(args) > 1 else None)
            )
        )
    else:
        raise ValueError("Choose register or train")
