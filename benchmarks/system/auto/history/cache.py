"""Produce a cache with no development or final scores. Resume by verifying completed fits."""

import sys
import json
from pathlib import Path
from time import monotonic
from tempfile import TemporaryDirectory
from ml_system.auto import open_search
from ml_system.auto.seal import publish, sha, encode
from .recipes import FILES, TARGETS, ORDER, SEEDS, HERE, card, dataset, fit


def populate(raw, root):
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    spec = {name: sha(HERE / name) for name in ("recipes.py", "cache.py", "data.json", "PROTOCOL.md")}
    spec.update(engine=open_search.sources())
    config = root / "sources.json"
    if not config.exists():
        with config.open("xb") as file:
            file.write(encode(spec))
    if json.loads(config.read_bytes()) != spec:
        raise ValueError("Cache must match original training code and environment")
    started = monotonic()
    for name in FILES:
        frame = dataset(raw, name)
        for seed in SEEDS if name in TARGETS else SEEDS[:1]:
            folder = root / f"{name}-{seed}"
            if not folder.exists():
                with TemporaryDirectory(dir=root) as tmp:
                    part = Path(tmp) / "task"
                    part.mkdir()
                    frame.to_csv(part / "source.csv", index=False)
                    open_search.export(part / "exchange", part / "source.csv", card(name, seed, 4))
                    timings = {k: fit(part / "exchange", k, seed) for k in ["native", *ORDER]}
                    publish(part / "fits.json", encode(dict(data=sha(part / "source.csv"), fits=timings)))
                    part.rename(folder)
            index = json.loads((folder / "fits.json").read_bytes())
            if (index["data"] != sha(folder / "source.csv")
                    or set(index["fits"]) != {"native", *ORDER}
                    or any(sha(folder / (k + ".csv")) != v["forecast"] for k, v in index["fits"].items())):
                raise ValueError("Changed cached input or predictions")
            print(folder.name, round(monotonic() - started, 2), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--download":
        for name in FILES:
            dataset(Path(sys.argv[2]), name, fetch=True)
    else:
        populate(*map(Path, sys.argv[1:]))
