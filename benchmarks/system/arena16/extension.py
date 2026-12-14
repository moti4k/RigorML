"""Six additional end-to-end trials. Publish the exact reviewed entries, including failures."""
import argparse
import json
from pathlib import Path
import numpy as np
from .data import SOURCES, HOME, prepare
from .study import save
from ml_system.arena.decision import run, Bank
from ml_system.arena.discovery import start
from ml_system.idea_memory import fingerprint

MORE = json.loads((HOME/"extension.json").read_text())


def setup(raw, root):
    root.mkdir(exist_ok=True, parents=True)
    SOURCES.update(MORE)
    manifest, packets = [], {}
    for i, n in enumerate(MORE):
        key = f"task{i+1}"
        d, domain = prepare(raw, n)
        state = start(d, domain, family=n)
        packets[key] = state["packet"]
        csv = d.x.copy()
        csv["target"] = d.y
        if d.timed:
            csv["step"] = d.clock
        csv.iloc[np.sort(np.r_[d.search, d.check])].to_csv(root/(key+".csv"), index=False, mode="x")
        csv.iloc[d.audit].drop(columns="target").to_csv(root/(key+"-query.csv"), index=False, mode="x")
        domain_hint = {"forecast": "Forecast the next value from previously observed lags. Time is excluded.",
                       "waveform": "Classify a completed uniformly sampled waveform in increasing column order.",
                       "table": "Predict a numeric response from continuous columns."}[domain]
        manifest.append(dict(name=key, source=n, csv=key+".csv", task=d.spec.task, metric=d.spec.measure,
                             group=None, target="target", time=d.spec.time, text=None,
                             brief=domain_hint+f" {len(d.search)+len(d.check)} labeled rows. Numeric predictors. "
                             f"Output width {d.width}."))
    save(root/"manifest.json", manifest)
    save(root/"packets.json", packets)


def arena(raw, root):
    SOURCES.update(MORE)
    agent = json.loads((root/"host.json").read_text())
    for i, n in enumerate(MORE):
        key = f"task{i+1}"
        d, domain = prepare(raw, n)
        state = start(d, domain, family=n)
        ticket = agent["choices"][key]
        if ticket["packet"] != fingerprint(state["packet"]):
            raise ValueError("Host summary mismatch")
        b = Bank(d, state)
        details, out = {}, {}
        for label in ("adaptive", "panel"):
            row, preds = run(b, policy=label, nominations=ticket, trials=4)
            details[label] = row
            out[label] = preds["selected"][-len(d.audit):]
            out["strong"] = preds["strong"][-len(d.audit):]
        np.savez_compressed(root/(key+"-arena.npz"), **out)
        save(root/(key+"-arena.json"), details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("setup", "arena"))
    parser.add_argument("raw", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    (setup if args.phase == "setup" else arena)(args.raw, args.root)


if __name__ == "__main__":
    main()
