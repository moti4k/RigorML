"""Build a historical calibration example from TRAIN only. No weights or test labels."""

import argparse
import json
from pathlib import Path
from statistics import mean

from ml_system.auto.seal import load, save, sha
from ml_system.idea_memory import fingerprint

HERE = Path(__file__).parent
ORIGINAL = "43b2a443dae88355c93f60b4eb6574657cf11ffa860a82edfa69ca51e90ec7f9"


def example():
    data = load(HERE / "curves.json", ORIGINAL)
    if sha(HERE / "panel.json") != data["source"]["panel"]:
        raise ValueError("Panel changed")
    panel = json.loads((HERE / "panel.json").read_bytes())
    common = dict(
        domain="offline-trace",
        metric="log_loss",
        direction="min",
        baseline="ucr-eight-v1",
    )
    scope = dict(
        common,
        design="ucr-v1-adam-16x2",
        pilot_units=16,
        target_units=256,
        data_fraction=1,
    )
    target = "FordA"

    def entry(name, training):
        pair = [c for c in data["cases"] if c["name"] == name]
        if len(pair) != 2 or pair[0]["split"] != pair[1]["split"]:
            raise ValueError("Mismatched splits")
        inputs = [c["curves"]["full"] for c in pair]

        def scores(step):
            return {
                k: mean(d[k]["curve"][str(step)]["loss"] for d in inputs)
                for k in inputs[0]
            }

        record = dict(
            panel="development",
            split_sha256=fingerprint([panel[name]["sha256"], pair[0]["split"]]),
            scope=scope,
            pilot=scores(16),
        )
        if training:
            record.update(family=name, final=scores(256))
        return record

    history = [entry(n, True) for n, d in panel.items() if d["subset"] == "development"]
    spec = dict(
        entry(target, False),
        history=history,
        context=dict(common, family=target),
        margin=0.005,
        max_miss=0.1,
        minimum_keep=2,
        confidence=0.95,
        looks=7,
    )
    # Illustrative costs only. These aren't measurements of the user's machine.
    host = dict(threads=1, ram_gib=2, gpus=0, vram_gib=0)
    jobs = [
        dict(
            host,
            id=k,
            method=k,
            branch=k,
            host="worker",
            seconds=60,
            upside=0.02,
            prior_win=0.25,
        )
        for k in spec["pilot"]
    ]
    plan = dict(
        context=spec["context"],
        history="local",
        mode="quality",
        hosts={"worker": host},
        active_seconds=720,
        reserve_seconds=240,
        candidates=jobs,
    )
    return spec, plan


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    folder = cli.parse_args().folder
    folder.mkdir(exist_ok=True, parents=True)
    spec, plan = example()
    save(folder / "pilot.json", spec)
    save(folder / "plan.json", plan)
