"""Verify the published records and recompute paired comparisons without retraining."""

from copy import deepcopy
from hashlib import sha256
from math import isclose, isfinite

from ml_system.auto.seal import encode, load
from . import run

ARCHIVE = "021b7dc1c74d2b3a3f4316275cd5ca13fcde2c1a1e0d9983c8b5b395625342dc"
PANEL = "748ea8e70226d70b60ca65948afda7276f24cdb86c02bf27717128eb6a63d89f"


def check_mix(rule, rows, models):
    weights = rule["weights"]
    if (
        not -1e-12 <= rule["gap"] <= 1e-6
        or not 12 <= rule["units"] <= rule["rows"] <= rows
        or not 1 <= rule["distinct"] <= len(models)
        or set(weights) - models
        or any(not 0 < w <= 1 + 1e-12 for w in weights.values())
        or not isclose(sum(weights.values()), 1, abs_tol=1e-10)
    ):
        raise ValueError("Invalid allocation")


def verify(record):
    panel = deepcopy(record)
    lock = panel.pop("lock")
    if panel["sources"]["tag"] != run.LEGACY or set(panel["runs"]) != run.case_ids():
        raise ValueError("Unexpected panel or historical version")
    models = {"native", *run.recipes.ORDER}
    for key, row in panel["runs"].items():
        name = key.rsplit("-", 1)[0]
        meta = run.FILES[name]
        losses = row.pop("loss")
        if (
            sum(row["rows"]) != meta["rows"]
            or sorted(row["order"]) != sorted(run.ARMS)
            or set(row["arms"]) != set(run.ARMS)
            or not all(isfinite(x) and x >= 0 for x in losses.values())
        ):
            raise ValueError("Incomplete run")
        n = row["rows"][1]
        labels = None
        for arm, result in row["arms"].items():
            outputs = run.OUTPUTS[arm].copy()
            if result["timeout"]:
                if result["cpu"] != run.CAP or len({losses[k] for k in outputs}) != 1:
                    raise ValueError("Inconsistent fallback")
            else:
                info = result["info"]
                if labels is None:
                    labels = info["classes"]
                if (
                    info["layout"] != row["layout"]
                    or info["classes"] != labels
                    or len(labels) != meta["classes"]
                    or not 0 < result["wall"] <= result["wall_total"]
                ):
                    raise ValueError("Inconsistent split or timing")
                if arm == "hybrid":
                    check_mix(info["local"], n, models)
                    pool = models.copy()
                    if info["auto"] is not None:
                        pool.add("external")
                        outputs.append("embedded")
                        if info["auto"]["tune_rows"] + info["stack"]["rows"] != n:
                            raise ValueError("Unexpected development row counts")
                    check_mix(info["stack"], n, pool)
                    if info["selected"] not in pool:
                        raise ValueError("Unexpected choice")
                elif arm == "previous":
                    check_mix(info["stack"], n, models)
            if outputs != result["outputs"]:
                raise ValueError("Unexpected outputs")
    if lock != PANEL or sha256(encode(panel)).hexdigest() != lock:
        raise ValueError("The audit no longer matches the pre-score panel")
    return run.summary(record)


SCALED = "9bab8016fd0d4f08ea9ef6ecbf6c9ae1f7c48b1e283c2d0b1636ef8a7f8432f8"


def sensitivity(report):
    """Report the adaptive follow-up separately, including its outlier dependence."""
    follow = load(run.HERE / "scaled.json", SCALED)
    if (
        follow["source"] != ARCHIVE
        or not follow["exploratory"]
        or set(follow["runs"]) != run.case_ids()
    ):
        raise ValueError("Unexpected follow-up")
    results = {}
    for seed in run.SEEDS:
        rows = {}
        for name in run.FILES:
            key = f"{name}-{seed}"
            losses = report["runs"][key]["loss"]
            rows[name] = dict(loss=dict(**losses, scaled=follow["runs"][key]["loss"]))
        results[seed] = {
            "all": run.paired(rows.values(), "hybrid", "scaled"),
            "without_xd6": run.paired(
                [v for k, v in rows.items() if k != "xd6"], "hybrid", "scaled"
            ),
        }
    return results


def main():
    report = load(run.HERE / "scores.json", ARCHIVE)
    for seed, result in verify(report).items():
        print(f"Seed {seed}   complete {result['complete']}/{len(run.FILES)}")
        rows = [report["runs"][f"{name}-{seed}"] for name in run.FILES]
        for arm, cost in result["costs"].items():
            loss = sum(row["loss"][arm] for row in rows) / len(rows)
            print(f"{arm:10} {loss:.5f} mean log loss", end="   ")
            print(f"{cost['cpu']:6.2f} CPU s   {cost['timeouts']} timeouts")
        for label, item in result["comparisons"].items():
            lo, hi = item["interval"]
            print(
                f"{label:21} {item['wins']:2}/{item['ties']:2}/{item['losses']:2}"
                f"   mean {item['mean']:+7.2%}   median {item['median']:+7.2%}"
                f"   95% [{lo:+.2%}, {hi:+.2%}]"
            )

    print("Exploratory only · rescaled penalty vs hybrid")
    for seed, result in sensitivity(report).items():
        print(
            f"{seed} all {result['all']['mean']:+.2%}, excluding xd6 {result['without_xd6']['mean']:+.2%}"
        )


if __name__ == "__main__":
    main()
