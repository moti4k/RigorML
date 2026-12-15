"""Replay public development curves and fixed test choices without training or network access."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
import numpy as np
from scipy.stats import spearmanr
from ml_system.auto.seal import load, sha
from .choose import decisions

HERE = Path(__file__).parent
PINS = {
    "curves": "43b2a443dae88355c93f60b4eb6574657cf11ffa860a82edfa69ca51e90ec7f9",
    "selected": "36662b25c03ab696e0ca819e9f6e829827cd9fb712a991c828be10596d5846e3",
    "audit": "c355f092bfa5c67826d55c9f6229b676cf91f76fd53549e3afdfc94e4bf0b298",
    "long": "a79789fb85775ab22da9be9336db420e4c8acecc175e40c25de7282a82bc9ba9",
}
KINDS = ("mlp", "conv", "gru", "lstm")
STEPS = (4, 16, 64, 256, 512, 1024)


def verify():
    packs = [load(HERE / f"{key}.json", digest) for key, digest in PINS.items()]
    fit, selected, audit, extension = packs
    codes = (fit["source"], selected, audit, extension["source"])
    if any(
        src["code"] != sha(HERE / f"{key}.py")
        for src, key in zip(codes, ("fit", "choose", "grade", "longer"))
    ) or (
        fit["source"]["panel"] != sha(HERE / "panel.json")
        or fit["source"]["protocol"] != sha(HERE / "PROTOCOL.md")
        or extension["source"]["protocol"] != sha(HERE / "LONG.md")
        or extension["source"]["original"] != selected["curves"]
        or selected["curves"] != PINS["curves"]
        or audit["choices"] != PINS["selected"]
    ):
        raise ValueError("The study or scoring code has changed")
    panel = json.loads((HERE / "panel.json").read_bytes())
    expected = [(name, seed) for name in panel for seed in (3001, 3002)]
    for pack in packs:
        if [(c["name"], c["seed"]) for c in pack["cases"]] != expected:
            raise ValueError("Unpaired cases")
    for case, choice, later in zip(
        fit["cases"], selected["cases"], extension["cases"], strict=True
    ):
        if decisions(case) != choice["choices"] or set(case["curves"]["full"]) != set(
            later["recipes"]
        ):
            raise ValueError("Different choice or recipes")
    return panel, [p["cases"] for p in packs]


def scores(x, y, n, subset="full"):
    if n <= 256:
        return {k: v["curve"][str(n)]["loss"] for k, v in x["curves"][subset].items()}
    return {k: v["endpoints"][str(n)]["loss"] for k, v in y["recipes"].items()}


def winner(loss):
    return min(loss, key=lambda k: (loss[k], k))


def screen(pairs, subset, n, target):
    failures = Counter()
    rho, regret = [], []
    for x, y in pairs:
        pilot = scores(x, y, n, subset)
        final = scores(x, y, target)
        top = sorted(pilot, key=lambda k: (pilot[k], k))[:2]
        best = winner(final)
        if best not in top:
            failures[best.split("-")[0]] += 1
        rho.append(
            float(
                spearmanr(
                    [pilot[k] for k in sorted(final)], [final[k] for k in sorted(final)]
                ).statistic
            )
        )
        regret.append(min(final[k] for k in top) / final[best] - 1)
    return dict(
        misses=sum(failures.values()),
        by_winner=failures,
        over_1pct=sum(r > 0.01 for r in regret),
        mean_relative=mean(regret),
        median_relative=median(regret),
        mean_spearman=mean(rho),
    )


def comparison(delta):
    return dict(
        wins=sum(x < 0 for x in delta),
        ties=sum(x == 0 for x in delta),
        losses=sum(x > 0 for x in delta),
        mean=mean(delta),
        median=median(delta),
    )


def late(pairs):
    leaders = {}
    rows = [{n: scores(x, y, n) for n in STEPS} for x, y in pairs]
    for n in STEPS:
        leaders[n] = Counter(winner(r[n]).split("-")[0] for r in rows)
    per_arch = {}
    for kind in KINDS:
        best = [
            {
                n: min(v for k, v in d.items() if k.startswith(kind + "-"))
                for n, d in r.items()
            }
            for r in rows
        ]
        per_arch[kind] = dict(
            end_1024_minus_256=comparison([b[1024] - b[256] for b in best]),
            best_late_minus_best_early=comparison(
                [min(b[512], b[1024]) - min(b[n] for n in STEPS[:4]) for b in best]
            ),
        )
    minima = [min((v, n, k) for n, d in r.items() for k, v in d.items()) for r in rows]
    return dict(
        leaders=leaders,
        best_step=Counter(n for _, n, _ in minima),
        best_architecture=Counter(k.split("-")[0] for _, _, k in minima),
        by_architecture=per_arch,
        max_prefix_error=max(
            v["max_error"] for _, y in pairs for v in y["recipes"].values()
        ),
        top_two_at_256=screen(pairs, "full", 256, 1024),
    )


def evaluate(panel, audit):
    policies = list(audit[0]["test_log_loss"])
    per_task = {}
    for name in panel:
        pair = [c for c in audit if c["name"] == name]
        losses = {k: mean(c["test_log_loss"][k] for c in pair) for k in policies}
        rel = {k: v / losses["exhaustive"] - 1 for k, v in losses.items()}
        per_task[name] = dict(
            subset=panel[name]["subset"],
            overlap=pair[0]["overlap"],
            mean_loss=losses,
            relative=rel,
        )
    reports = {}
    for subset in ("development", "replication"):
        for clean in (False, True):
            rows = [
                c["relative"]
                for c in per_task.values()
                if c["subset"] == subset and not (clean and c["overlap"])
            ]
            delta = [r["diverse"] - r["successive"] for r in rows]
            draws = (
                np.random.default_rng(3011)
                .choice(delta, size=(10000, len(delta)))
                .mean(1)
            )
            reports[subset + ("_without_overlap" if clean else "")] = dict(
                tasks=len(rows),
                relative={
                    k: comparison([r[k] for r in rows])
                    for k in policies
                    if k != "exhaustive"
                },
                diverse_minus_successive=dict(
                    **comparison(delta),
                    ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
                ),
            )
    return dict(panels=reports, tasks=per_task)


def pooled(panel, fit):
    """Exploratory example. Rank two-seed mean losses, never average test labels."""
    result = {}
    for name in panel:
        pair = [c for c in fit if c["name"] == name]

        def avg(step):
            values = [scores(c, None, step) for c in pair]
            return {k: mean(d[k] for d in values) for k in values[0]}

        early, final = avg(16), avg(256)
        order = sorted(early, key=lambda k: (early[k], k))
        best = winner(final)
        result[name] = dict(
            subset=panel[name]["subset"],
            pilot_rank=order.index(best) + 1,
            absolute_regret=min(final[k] for k in order[:2]) - final[best],
        )
    return result


def report():
    panel, (fit, choices, audit, extension) = verify()
    pairs = list(zip(fit, extension, strict=True))
    cpu = dict(
        initial=sum(
            r["curve"]["256"]["cpu"]
            for c in fit
            for d in c["curves"].values()
            for r in d.values()
        ),
        extended_including_repeat=sum(
            v["endpoints"]["1024"]["cpu"]
            for y in extension
            for v in y["recipes"].values()
        ),
        policies={
            k: sum(c["choices"][k]["estimated_fit_cpu"] for c in choices)
            for k in choices[0]["choices"]
        },
    )
    return dict(
        cpu_seconds=cpu,
        exploratory_pooled=pooled(panel, fit),
        screen_at_256={
            f"{subset}_{n}": screen(pairs, subset, n, 256)
            for subset in ("quarter", "full")
            for n in STEPS[:4]
        },
        extension=late(pairs),
        test=evaluate(panel, audit),
    )


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
