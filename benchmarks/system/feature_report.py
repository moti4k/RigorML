"""Recheck decisions, held contrasts and paired study summaries without raw inputs."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from ml_system import synthesis
from ml_system.sealed import read

ROOT = Path(__file__).parent
REFERENCES = {
    "ramps_vs_raw_linear": ("ramps", "raw_linear"),
    "products_vs_raw_linear": ("products", "raw_linear"),
    "oblique_vs_raw_hist": ("oblique", "raw_hist"),
    "original": ("selected", "original"),
}
EXTRA = {"two_seeds": ("selected", "two_seeds"), "ramp_panel": ("ramp_panel", "original")}


def check(condition):
    if not condition:
        raise ValueError("Inconsistent feature study")


def summary(gains, seed):
    net = np.where(np.abs(gains) > 1e-10, np.sign(gains), 0)
    draws = np.random.default_rng(seed).choice(net, (10_000, len(net))).mean(1)
    return dict(wins=int(sum(net > 0)), ties=int(sum(net == 0)), losses=int(sum(net < 0)),
                net=float(net.mean()), interval=np.quantile(draws, [.025, .975]).tolist())


def replay_decision(report):
    data = report["feature_search"]
    check(data["controls"] == synthesis.CONTROLS)
    chosen = {}
    for key, raw in synthesis.CONTROLS.items():
        comp = data["comparisons"][key]
        gain, deltas = comp["gain"], comp["fold_gains"]
        check(len(deltas) == 3 and comp["control"] == raw and np.isfinite([gain, *deltas]).all())
        vetoes = []
        if gain <= .001:
            vetoes.append("margin")
        if sum(x > 1e-12 for x in deltas) < 2:
            vetoes.append("majority")
        if report["split"] == "time" and deltas[-1] <= 1e-12:
            vetoes.append("latest")
        check(vetoes == comp["vetoes"])
        if not vetoes and (raw not in chosen or gain > chosen[raw][0]):
            chosen[raw] = gain, key
    check(report["recipes"] == [chosen.get(name, (0, name))[1] for name in synthesis.BASE])


def replay(seed, root=ROOT):
    data = read(root / f"feature-c{seed}-results.json")
    panels = data["panels"]
    refs = dict(REFERENCES)
    prior = {k: read(root / f"decision-{k}-results.json")["panels"] for k in ("c95", "c96")}
    if seed == 99:
        refs.update(EXTRA)
        check(panels.keys() == read(root / "feature-c99.json")["cases"].keys())
    elif seed == 98:
        expected = set()
        for k in prior:
            spec = read(root / f"decision-{k}.json")
            expected.update(r["name"] for r in spec["cases"] if r["family"] != "text"
                            and r["name"] not in {"efficiency", "car", "tictactoe"})
        check(panels.keys() == expected)
    else:
        raise ValueError("Unknown study")
    seconds = 0.
    outcomes = {ref: [] for ref in refs}
    for name, row in panels.items():
        rep, source = row["report"], row["source"]
        check(rep["task"] == name and rep["strategy"] == "features" and rep["fits"] == row["attempts"] == 24)
        check(rep["scores"].keys() == row["forecast_sha256"].keys() and rep["resampling"]["draws"] == 128)
        replay_decision(rep)
        if rep["recipes"] == synthesis.BASE:
            check(row["forecast_sha256"]["selected"] == row["forecast_sha256"]["original"])
        scores = dict(rep["scores"], **row.get("scores_extra", {}))
        seconds += sum(row["fit_seconds"].values())
        if seed == 98:
            old = prior[source["study"]][source["key"]]
            check(all(old[k] == rep[k] for k in ("task", "metric", "higher", "split", "held_rows")))
            sel = "transfer" if source["study"] == "c95" else "original"
            for k in ("selected", "pooled", "incumbent"):
                check(abs(old["scores"][k] - scores[sel if k == "selected" else k]) <= 1e-10)
        else:
            extra = row["second"]["budget"]
            check(extra["attempts"] == 12 and row["second"]["lock"] == rep["freeze"])
            for phase, count in (("development", 9), ("refit", 3)):
                check(extra[phase]["ok"] == count)
                seconds += extra[phase]["seconds"]
        for ref, (candidate, control) in refs.items():
            gain = (scores[candidate]-scores[control]) * (1 if rep["higher"] else -1)
            rec = row["comparisons"][ref]
            check(abs(gain-rec["gain"]) <= 1e-12 and rec["reference"] == scores[control])
            outcomes[ref].append(gain)
    return dict(tasks=len(panels), held_rows=sum(row["report"]["held_rows"] for row in panels.values()),
                fits=(24 if seed == 98 else 36)*len(panels), fit_seconds=round(seconds, 3),
                splits=dict(Counter(row["report"]["split"] for row in panels.values())),
                comparisons={k: dict(summary(v, seed), status=dict(Counter(
                    p["comparisons"][k]["status"] for p in panels.values()))) for k, v in outcomes.items()})


if __name__ == "__main__":
    print(json.dumps({f"C{n}": replay(n) for n in (98, 99)}, indent=2, allow_nan=False))
