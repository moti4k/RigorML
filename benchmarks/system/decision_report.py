"""Replay C95 and C96 summary statistics, menu permutations and named choices offline."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

from ml_system.campaign.blind import digest
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.stability import freeze

from .decision_ballot import question
from .decision_data import SPEC
from .decision_validation import SPEC as CONFIRMATION


def prefix(spec):
    return spec.stem + "-"


def serialized_hash(record):
    data = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return sha256(data.encode()).hexdigest()


def check_mixture(report, menu):
    if (report["strategy"] != "resampled" or report["resampling"]["draws"] != 128
            or report["resampling"]["seed"] != 367 or report["resampling"]["units"] < 2):
        raise ValueError("Missing or invalid resampling receipt")
    rule = report["selected"]
    parts = rule["mixture"]
    options = [row["rule"] for row in menu["options"]]
    if (any(row["rule"] not in options or not 0 < row["weight"] <= 1 for row in parts)
            or abs(sum(row["weight"] for row in parts)-1) > 1e-12):
        raise ValueError("Invalid prediction weights or members")
    effective = 1.0 / sum(row["weight"]**2 for row in parts)
    if abs(effective - report["resampling"]["effective_options"]) > 1e-10:
        raise ValueError("Inconsistent effective option count")
    if menu["metric"] == "f1":
        cutoff = sum(row["weight"] * row["rule"].get("threshold", .5) for row in parts)
        if abs(rule["threshold"] - cutoff) > 1e-12:
            raise ValueError("Averaged threshold changed")


def outcome(gain):
    return int(gain > 1e-10) - int(gain < -1e-10)


def compare(records, a, b):
    # Replicates and prompt orders are paired within task before resampling sources.
    sources = sorted({r["source"] for r in records})
    wins, n = np.zeros(len(sources)), np.zeros(len(sources))
    signs = []
    families = {}
    for row in records:
        i = sources.index(row["source"])
        direction = 1 if row["higher"] else -1
        sign = outcome(direction * (row["scores"][a] - row["scores"][b]))
        signs.append(sign)
        wins[i] += sign
        n[i] += 1
        families.setdefault(row["family"], []).append(sign)
    sample = np.random.default_rng(95).integers(len(sources), size=(10000, len(sources)))
    low, high = np.quantile(wins[sample].sum(1) / n[sample].sum(1), [.025, .975]).tolist()

    def counts(values):
        return dict(wins=values.count(1), ties=values.count(0), losses=values.count(-1))

    return dict(**counts(signs), by_family={k: counts(v) for k, v in families.items()},
                net_rate=sum(signs)/len(records), interval=[low, high],
                passed=low > 0 and all(sum(v) >= 0 for v in families.values()))


def summary(config, report, votes, menus):
    spec = read(config)
    confirmation = config == CONFIRMATION
    panels = report["panels"]
    rows = []
    if report["protocol"] != sha(config) or report["cli"]["model"] != spec["model"]:
        raise ValueError("Wrong protocol or Codex configuration")
    if serialized_hash({k: serialized_hash(m) for k, m in menus.items()}) != report["inputs"]["menus"]:
        raise ValueError("Changed development tables")
    if set(menus) != set(panels) or set(votes) != set(panels):
        raise ValueError("Missing or unexpected panels")
    order_changes = switches = blocked = 0
    tokens = Counter()
    seconds = []
    for case in spec["cases"]:
        keys = [f"{case['name']}-{s}" for s in spec["seeds"][:1 if case["family"] == "time" else 2]]
        if confirmation:
            keys = [case["name"]]
        outcomes = []
        for key in keys:
            r, menu, ballot = panels[key], menus[key], votes[key]
            if (r["fits"] != 12 or r["task"] != case["name"] or r["metric"] != case["metric"]
                    or menu["higher"] != r["higher"] or menu["metric"] != case["metric"] or len(ballot) != 2):
                raise ValueError("Mismatched task or budget")
            expected = {role: menu[role] for role in ("incumbent", "pooled", "selected")}
            if confirmation:
                check_mixture(r, menu)
                expected["transfer"] = expected["selected"]
                expected["selected"] = "resampled"
            for order, answer in enumerate(ballot):
                prompt, indices = question(menu, key, order)
                response = answer["response"]
                if (digest(prompt) != answer["prompt"] or not 0 <= response["choice"] < len(indices)
                        or indices[response["choice"]] != answer["index"]):
                    raise ValueError("Invalid ballot or menu ordering")
                expected[f"alternative{order}"] = answer["index"]
                tokens.update(response["usage"])
                seconds.append(response["seconds"])
            if expected != r["choices"] or set(r["scores"]) != set(expected):
                raise ValueError("Incorrect choice")
            for role, index in expected.items():
                for other in expected:
                    if ((index == expected[other] and r["outputs"][role] != r["outputs"][other])
                            or (r["outputs"][role] == r["outputs"][other] and
                                r["scores"][role] != r["scores"][other])):
                        raise ValueError("Identical forecasts should have identical grades")
            s = r["scores"]
            order_changes += expected["alternative0"] != expected["alternative1"]
            selection = r["outputs"] if confirmation else expected
            switches += selection["selected"] != selection["incumbent"]
            blocked += menu["selected"] != menu["pooled"]
            outcomes.append(dict(selected=s["selected"], incumbent=s["incumbent"], pooled=s["pooled"],
                                 codex=mean([s["alternative0"], s["alternative1"]])))
            if confirmation:
                outcomes[-1]["transfer"] = s["transfer"]
        rows.append(dict(**case, higher=panels[keys[0]]["higher"], split=panels[keys[0]]["split"],
                         panels=len(keys), scores={k: mean(r[k] for r in outcomes) for k in outcomes[0]}))
    if sum(row["panels"] for row in rows) != len(panels):
        raise ValueError("Panel coverage differs from design")
    comparisons = {b: compare(rows, "selected", b) for b in ("codex", "incumbent", "pooled")}
    if confirmation:
        comparisons["transfer"] = compare(rows, "selected", "transfer")
    primary = ("codex", "pooled") if confirmation else ("codex", "incumbent")
    return dict(tasks=rows, comparisons=comparisons, sources=len(spec["sources"]), panels=len(panels),
                answers=len(seconds), different_choices_after_shuffle=order_changes,
                replacements=switches, declined_pooled=blocked, codex_tokens=dict(tokens),
                inference_seconds=sum(seconds), fits=sum(r["fits"] for r in panels.values()),
                training_seconds=sum(r["training_seconds"] for r in panels.values()),
                gate=all(comparisons[k]["passed"] for k in primary))


def collect(root, destination, config):
    menus = {k: read(root / "menus" / f"{k}.json") for k in read(root / "panel.json")}
    path = destination / (prefix(config) + "menus.json.gz")
    blob = gzip.compress(json.dumps(menus, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
    if not path.exists():
        path.write_bytes(blob)
    if path.read_bytes() != blob:
        raise ValueError("Decision tables changed")
    for item in ["votes.json", "results.json"]:
        freeze(destination / (prefix(config) + item), read(root / item))


def replay(directory, config=SPEC):
    menus = json.loads(gzip.decompress((directory / (prefix(config) + "menus.json.gz")).read_bytes()))
    report = read(directory / (prefix(config) + "results.json"))
    ballots = read(directory / (prefix(config) + "votes.json"))
    if report["inputs"]["votes"] != sha(directory / (prefix(config) + "votes.json")):
        raise ValueError("Changed vote file")
    return summary(config, report, ballots, menus)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", type=Path)
    cli.add_argument("--directory", type=Path, default=SPEC.parent)
    cli.add_argument("--study", choices=("c95", "c96"), default="c95")
    args = cli.parse_args()
    config = CONFIRMATION if args.study == "c96" else SPEC
    path = args.directory / (prefix(config) + "summary.json")
    if args.collect:
        collect(args.collect, args.directory, config)
        freeze(path, replay(args.directory, config))
    data = replay(args.directory, config)
    if read(path) != data:
        raise ValueError("Summary drift")
    print(json.dumps(data["comparisons"], indent=2))
