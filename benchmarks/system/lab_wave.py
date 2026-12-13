"""Prepare the first five-source coordination transfer experiment. No audit results are read here."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.system.pilot_sources import fetch, read, member, save, shuffled
from ml_system.fit_budget import sha

SOURCES = {
    236: ("seeds.zip", "5033bd71b24592fa70d9b3cc5be02332dc6d03d0b27e6655e6d553f39afab323",
          "accuracy", "Classify a wheat kernel by its measured geometry."),
    182: ("concrete+slump+test.zip", "68d6a6813261bf8ecf79d8d7cc82b665bd5e9e6800c7705a16e671688c78e491",
          "rmse", "Predict fresh concrete slump from the mixture without later test results."),
    149: ("statlog+vehicle+silhouettes.zip", "66ca807d5be5e3403cf035a579e85113880c3019d6cde825670deff05a4a71e0",
          "accuracy", "Classify a vehicle silhouette from shape descriptors."),
    252: ("climate+model+simulation+crashes.zip", "fe8c0c2b79d1beedf31fbca2db8a97cec3c1b773ee29ed3357a2ff1dc8dd12d0",
          "log_loss", "Predict the simulation outcome probability from physics settings."),
    545: ("data.csv", "a0d9b19693f0bde9a59a6a6e886df0456008fab1c3a406178a76e7c4440e95b3",
          "log_loss", "Predict rice variety probabilities from image measurements."),
}


def prepare(k, cache):
    filename, checksum, _, _ = SOURCES[k]
    spec = dict(url=f"https://archive.ics.uci.edu/static/public/{k}/{filename}",
                family=str(k), source_sha256=checksum)
    raw = fetch(spec, cache)
    if k == 236:
        df = read(member(raw, "seeds_dataset.txt"), header=None, sep=r"\s+")
    elif k == 182:
        df = read(member(raw, "slump_test.data")).iloc[:, 1:9]
    elif k == 149:
        # The CSV mirror contains one shifted line with a numeric target. Preserve all official rows.
        parts = [member(raw, f"xa{i}.dat").strip() for i in "abcdefghi"]
        df = read(b"\n".join(parts), sep=r"\s+", header=None)
        if df.shape != (846, 19) or set(df[18]) != {"bus", "saab", "van", "opel"}:
            raise ValueError("Unexpected silhouette schema")
    elif k == 252:
        df = read(member(raw, "pop_failures.dat"), sep=r"\s+").drop(columns=["Study", "Run"])
    else:
        df = read(raw)
    df.columns = [f"field{i}" for i in range(len(df.columns)-1)] + ["target"]
    # Remove all exact repeated input signatures independently of output, then shuffle the source order.
    df = df.loc[~df.iloc[:, :-1].astype(float).duplicated(keep=False)]
    if df.isna().any().any():
        raise ValueError("Incomplete fields in wave input")
    if k != 182 and df.target.value_counts().min() < 12:
        raise ValueError("Insufficient class support")
    data = shuffled(df, f"source-{k}").to_csv(index=False, lineterminator="\n").encode()
    return data, dict(rows=len(df), csv=sha256(data).hexdigest(), **spec)


def make_plan(root, pilot, cache):
    pilot = pilot.resolve()
    rows = json.loads((pilot / "manifest.json").read_text())
    def prior(name, seed):
        item = next(i for i in rows if i["name"] == name)
        file = pilot / item["csv"]
        if sha(file) != item["csv_sha256"]:
            raise ValueError("Changed pilot CSV")
        task = dict(name="prior", target=item["target"], metric=item["metric"],
                    split="group" if item["group"] else "iid", group=item["group"])
        return dict(csv=str(file), family=item["family"],
                    config=dict(task=task, brief=item["brief"], seed=seed, max_fits=16, folds=3))
    research = [prior(name, 42) for name in ("fruit", "rooms", "motor")]
    cases, manifest = [], {}
    for k, (_, _, metric, brief) in SOURCES.items():
        data, manifest[str(k)] = prepare(k, cache)
        file = root.resolve() / f"case-{k}.csv"
        save(file, data)
        for seed in (301, 797):
            task = dict(name="anonymous", target="target", metric=metric, split="iid")
            cases.append(dict(csv=str(file), family=f"uci-{k}",
                              config=dict(task=task, brief=brief, seed=seed, max_fits=16, folds=3)))
    cases.extend(prior("hulls", seed) for seed in (301, 797))
    plan = dict(research=research, cycles=[dict(level="coordination", scope="iid", cases=cases)],
                minimum=.002, severe=.05, purpose="contest", max_fits=432)
    for name, value in (("wave-sources.json", manifest), ("protocol.json", plan)):
        save(root / name, (json.dumps(value, indent=2) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    make_plan(args.folder, args.pilot, args.cache)
