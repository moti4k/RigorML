"""Freeze the development decisions, then score once in a separate process."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from examples.research import group_surfaces
from ml_system.auto import regimes
from . import inputs

STAGES = (4, 16, 48, 96)
NAMES = ["ridge", "trees", "boost", "mlp"]
ARMS = ["single", "mean", "grid", "random", "spread", "neighbor", "combined"]


def clock():
    return np.array([process_time(), perf_counter()])


def cost(start):
    return (clock() - start).tolist()


def train(x, y, g, q, with_surface):
    scaler = StandardScaler().fit(x)
    a, b = scaler.transform(x), scaler.transform(q)
    result = np.empty((len(STAGES), len(q), len(NAMES)))
    result[:, :, 0] = Ridge(alpha=1).fit(a, y).predict(b)
    trees = ExtraTreesRegressor(
        n_estimators=4, random_state=76, n_jobs=1, warm_start=True
    )
    boost = HistGradientBoostingRegressor(
        max_iter=4,
        max_leaf_nodes=15,
        random_state=76,
        warm_start=True,
        early_stopping=False,
    )
    mlp = MLPRegressor(hidden_layer_sizes=(32, 16), random_state=76, solver="adam")
    center = y.mean()
    scale = y.std() or 1.0
    z = (y - center) / scale
    last = 0
    times = []
    for i, stage in enumerate(STAGES):
        start = clock()
        result[i, :, 1] = trees.set_params(n_estimators=stage).fit(x, y).predict(q)
        result[i, :, 2] = boost.set_params(max_iter=stage).fit(x, y).predict(q)
        for _ in range(last, stage):
            mlp.partial_fit(a, z)
        result[i, :, 3] = mlp.predict(b) * scale + center
        last = stage
        times.append(cost(start))
    surface = group_surfaces.predict(x, y, g, q) if with_surface else None
    if not np.isfinite(result).all():
        raise ValueError("Invalid learning curve")
    return result, surface, times


def picks(names, curves, y):
    # Score complete OOF panels rather than averaging fold scores.
    losses = np.sqrt(np.mean((curves - y[:, None]) ** 2, axis=1))
    order = np.argsort(losses, axis=1, kind="stable")
    final = order[-1]
    result = {}
    for step, ids, values in zip(STAGES, order, losses):
        keep = ids[:2]
        selected = next(j for j in final if j in keep)
        result[str(step)] = dict(
            oof=dict(zip(names, values.tolist())),
            keep=[names[i] for i in keep],
            chosen=names[selected],
            miss=bool(final[0] not in keep),
        )
    return result


def decide(p, y, q, x, query, names):
    start = clock()
    loss = np.sqrt(np.mean((p - y[:, None]) ** 2, axis=0))
    single = loss.argmin()
    out = dict(single=q[:, single], mean=q.mean(axis=1))
    shared = clock()
    conditional, summary = regimes.predict(p, y, q)
    out.update(grid=q @ summary["global_weights"], spread=conditional)
    learned = clock()
    out["random"] = regimes.predict(p, y, q, placebo=True)[0]
    permuted = clock()
    out["neighbor"] = regimes.neighbor(p, y, q, x, query)
    out["combined"] = (out["spread"] + out["neighbor"]) / 2
    end = clock()
    base = shared - start
    times = dict(
        single=base,
        mean=base,
        grid=learned - start,
        spread=learned - start,
        random=base + permuted - learned,
        neighbor=base + end - permuted,
        combined=learned - start + end - permuted,
    )
    return dict(
        models=names,
        oof=dict(zip(names, loss.tolist())),
        best=names[single],
        policy=summary,
        seconds={k: v.tolist() for k, v in times.items()},
        pred={k: v.tolist() for k, v in out.items()},
    )


def freeze(root, task):
    start = clock()
    x, y, g = inputs.data(root, task)
    fit, test, folds = inputs.split(task, g)
    extra = task in ("heating", "cooling")
    names = NAMES + ["surfaces"] if extra else NAMES
    load = clock()
    curves = []
    surfaces = []
    order = []
    times = []
    for i, j in folds:
        v = fit[j]
        f = fit[i]
        pred, more, spent = train(x[f], y[f], g[f], x[v], extra)
        curves.append(pred)
        order.extend(v)
        times.append(spent)
        if extra:
            surfaces.append(more)
    if len(set(order)) != len(order):
        raise ValueError("Not a single OOF partition")
    oof = np.concatenate(curves, axis=1)
    final, more, refit = train(x[fit], y[fit], g[fit], x[test], extra)
    inner = oof[-1]
    outer = final[-1]
    if extra:
        inner = np.column_stack([inner, np.concatenate(surfaces)])
        outer = np.column_stack([outer, more])
    dev = y[order]
    early = picks(NAMES, oof, dev)
    meta = clock()
    decision = decide(inner, dev, outer, x[order], x[test], names)
    return dict(
        **decision,
        curve=early,
        fit=len(fit),
        oof_rows=len(order),
        test=test.tolist(),
        units=int(len(np.unique(g[test]))),
        load=(load - start).tolist(),
        train=(meta - load).tolist(),
        stage_costs=np.sum(times, axis=0).tolist(),
        refit_stages=refit,
        raw={k: v.tolist() for k, v in zip(names, outer.T)},
        freeze_total=cost(start)
    )


def grade(root, task, row):
    start = clock()
    _, labels, g = inputs.data(root, task)
    _, test, _ = inputs.split(task, g)
    if test.tolist() != row["test"] or set(row["pred"]) != set(ARMS):
        raise ValueError("Changed boundary or strategies")
    y = labels[test]

    def metrics(vectors):
        results = {}
        for name, p in vectors.items():
            a = np.asarray(p, float)
            if a.shape != y.shape or not np.isfinite(a).all():
                raise ValueError("Invalid predictions")
            results[name] = float(np.sqrt(np.mean((y - a) ** 2)))
        return results

    final = metrics(row["raw"])
    arms = metrics(row["pred"])
    if arms["single"] != final[row["best"]]:
        raise ValueError("Unexpected baseline")
    retained = row["curve"]
    for info in retained.values():
        info["outer"] = final[info["chosen"]]
        info["relative_cost"] = info["outer"] / final[retained["96"]["chosen"]] - 1
    record = {k: v for k, v in row.items() if k not in ("raw", "pred", "test")}
    return dict(
        **record,
        outer_rows=len(y),
        outer=arms,
        individual=final,
        grade_total=cost(start)
    )


def signature():
    return {
        Path(f).name: inputs.sha(Path(f).read_bytes())
        for f in [
            __file__,
            inputs.__file__,
            regimes.__file__,
            group_surfaces.__file__,
            inputs.ARCHIVES,
        ]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--expect")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        inputs.fetch(args.root)
    if args.expect is None:
        tasks = {}
        for task in inputs.TASKS:
            tasks[task] = freeze(args.root, task)
            print(
                "Froze", task, tasks[task]["freeze_total"], file=sys.stderr, flush=True
            )
        start = clock()
        raw = json.dumps(
            dict(tasks=tasks, sources=signature()), allow_nan=False
        ).encode()
        with args.lock.open("xb") as f:
            f.write(raw)
        print("Lock overhead", cost(start), file=sys.stderr)
        print(inputs.sha(raw))
        return
    start = clock()
    raw = args.lock.read_bytes()
    if inputs.sha(raw) != args.expect:
        raise ValueError("Lock digest mismatch")
    frozen = json.loads(raw)
    if frozen["sources"] != signature() or list(frozen["tasks"]) != list(inputs.TASKS):
        raise ValueError("Study changed")
    read = cost(start)
    report = {k: grade(args.root, k, v) for k, v in frozen["tasks"].items()}
    for row in report.values():
        # Charge every arm the entire joint freeze and grading, plus one second
        # of serialization reserve (verify against stderr).
        total = np.array(row["freeze_total"]) + row["grade_total"] + read + 1
        if np.any(total > [180, 300]):
            raise ValueError("Shared per-task allowance exceeded")
        row["charged_upper"] = total.tolist()
    print(
        json.dumps(
            dict(receipt=args.expect, sources=frozen["sources"], tasks=report),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
