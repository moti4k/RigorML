"""Reproduce the three-stage experiment-choice study. Supply a private data directory."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import platform
from time import perf_counter, process_time
from urllib.request import urlopen

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

from ml_system.auto import seal, shortlist, refit_choice

SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())
MORE = json.loads(Path(__file__).with_name("additional.json").read_text())
FIXED = ("hist", "extra", "degree2", "local", "shallow", "radial")
ALL = ("linear",) + FIXED
SEED = 931


def table(folder, name, download):
    file = folder / (name + ".csv")
    meta = (SOURCES | MORE)[name]
    if download and not file.exists():
        with urlopen(meta["source"], timeout=45) as stream:
            raw = stream.read(8_000_000)
        if sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError(f"Unverified download for {name}")
        with file.open("xb") as f:
            f.write(raw)
    if seal.sha(file) != meta["sha256"]:
        raise ValueError(f"Changed input for {name}")
    d = pd.read_csv(file).drop(columns="rownames")
    unit = None
    clock = None
    positive = None
    if name == "CASchools":
        unit = d.pop("county")
        y = d.pop("read")
        d = d.drop(columns=["school", "district", "math"])
    elif name == "check_times":
        d = (
            d.loc[d.status == 1]
            .drop(columns=["package", "status"])
            .reset_index(drop=True)
        )
        y = np.log1p(d.pop("check_time"))
    elif name == "wa_churn":
        y = d.pop("churn")
        positive = "Yes"
        d = d.drop(columns=["female", "senior_citizen"])
    elif name == "College":
        y = d.pop("Private")
        positive = "Yes"
    elif name == "cars04":
        y = d.pop("msrp")
        unit = d.pop("name").str.split().str[0]
        d = d.drop(columns="dealer_cost")
    elif name == "biomass":
        unit = d.pop("sample")
        y = d.pop("HHV")
        d = d.drop(columns="dataset")
    elif name == "Cigar":
        clock = d["year"]
        y = d.pop("sales")
        d["state"] = d.state.astype(str)
    elif name == "Fatalities":
        unit = d["state"]
        y = 10000 * d["fatal"] / d["pop"]
        d = d[
            "year miles unemp income emppop beertax drinkage dry breath jail service".split()
        ]
    elif name == "Chicago":
        clock = pd.to_datetime(d.pop("date"))
        y = d.pop("ridership")
        d = d.loc[:, "Austin":"California"].copy()
        d["weekday"] = clock.dt.weekday.astype(str)
        d["month"] = clock.dt.month.astype(str)
    elif name == "Computers":
        clock = d["trend"]
        y = d.pop("price")
    elif name == "OJ":
        clock = d["WeekofPurchase"]
        y = d.pop("Purchase")
        positive = "CH"
        d = d[
            "PriceCH PriceMM DiscCH DiscMM SpecialCH SpecialMM StoreID".split()
        ].copy()
        d["StoreID"] = d.StoreID.astype(str)
    elif name == "email":
        clock = pd.to_datetime(d.pop("time"), utc=True).dt.floor("D")
        y = d.pop("spam")
        positive = 1
        d = d.drop(columns="sent_email")
    elif name == "Sacramento":
        unit = d.pop("zip")
        y = d.pop("price")
    elif name == "epa2021":
        unit = d["carline"]
        y = d.pop("comb_mpg")
        d = d[
            "engine_displacement no_cylinders air_aspir_method transmission no_gears drive_sys fuel_usage class car_truck".split()
        ]
    elif name == "Heating":
        y = d.pop("depvar")
        positive = "gc"
        d = d.drop(columns=["idcase"] + [k for k in d if k.startswith("pb.")])
    elif name == "RecreationDemand":
        y = d.pop("trips")
        positive = "nonzero"
        d = d.drop(columns=["quality", "userfee"])
    elif name == "hpc_data":
        y = d.pop("class")
        positive = "M or L"
    else:
        y = d.pop(
            {
                "car_prices": "Price",
                "deliveries": "time_to_delivery",
                "HousePrices": "price",
            }[name]
        )
    if y.isna().any():
        raise ValueError("Missing target")
    if positive is not None:
        y = (
            (y > 0)
            if positive == "nonzero"
            else y.isin(["M", "L"]) if positive == "M or L" else (y == positive)
        )
    hashes = pd.util.hash_pandas_object(d, index=False)
    units = clock if clock is not None else unit if unit is not None else hashes
    if units.isna().any():
        raise ValueError("Missing key")
    codes, keys = pd.factorize(units, sort=True)
    order = np.arange(len(keys))
    if clock is None:
        np.random.default_rng(SEED).shuffle(order)
    ranks = order[codes]
    segment = (ranks * 5) // len(keys)
    indices = [np.flatnonzero(segment < 2)] + [
        np.flatnonzero(segment == i) for i in (2, 3, 4)
    ]
    if not all(len(i) > 0 for i in indices) or len(np.unique(ranks[indices[1]])) < 2:
        raise ValueError("Not enough units")
    if clock is not None:
        indices = [i[np.argsort(ranks[i], kind="stable")] for i in indices]
    return (
        d,
        y.to_numpy(dtype=float),
        positive is not None,
        clock is not None,
        indices,
        ranks,
        hashes.to_numpy(),
    )


def fit(name, x, y, binary, train, test, pilot):
    start = process_time()
    num = list(x.select_dtypes(include="number"))
    cat = [k for k in x if k not in num]
    prep = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True),
                    StandardScaler(),
                ),
                num,
            ),
            (
                "nominal",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat,
            ),
        ],
        sparse_threshold=0,
    )
    a = prep.fit_transform(x.iloc[train])
    b = prep.transform(x.iloc[test])
    if name in ("hist", "shallow"):
        shallow = name == "shallow"
        model = (
            HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
        )(
            random_state=SEED,
            max_iter=28 if pilot else 120,
            learning_rate=0.08,
            max_leaf_nodes=5 if shallow else 24,
            l2_regularization=4 if shallow else 0.1,
            early_stopping=False,
        )
    elif name == "extra":
        model = (ExtraTreesClassifier if binary else ExtraTreesRegressor)(
            n_estimators=24 if pilot else 128,
            min_samples_leaf=3,
            random_state=SEED,
            n_jobs=1,
        )
    elif name == "local":
        model = (KNeighborsClassifier if binary else KNeighborsRegressor)(
            n_neighbors=min(15, len(train)), weights="distance"
        )
    else:
        model = LogisticRegression(C=0.3, max_iter=1500) if binary else Ridge(alpha=4)
        if name == "radial":
            model = make_pipeline(
                RBFSampler(
                    n_components=96 if pilot else 384,
                    gamma=1 / a.shape[1],
                    random_state=SEED,
                ),
                model,
            )
        if name == "degree2":
            model = make_pipeline(PolynomialFeatures(include_bias=False), model)
    model.fit(a, y[train])
    p = (
        np.clip(model.predict_proba(b)[:, 1], 1e-6, 1 - 1e-6)
        if binary
        else model.predict(b)
    )
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite prediction")
    return p, process_time() - start


def candidates(models, bank, y, binary):
    result = {}
    for size in (1, 2):
        for fit in combinations(models, size):
            v = np.mean([bank[k] for k in fit], axis=0)
            score = np.mean(shortlist.losses(binary, y, v))
            result[fit] = float(score if binary else np.sqrt(score))
    return result


def profile(x, y, train, check, units, hashes):
    seen = set(hashes[train])
    held = hashes[check]
    if set(units[train]) & set(units[check]):
        raise ValueError("Unit leakage")
    return dict(
        train=len(train),
        check=len(check),
        train_units=len(set(units[train])),
        check_units=len(set(units[check])),
        overlap=0,
        seen_patterns=int(sum(k in seen for k in held)),
        null_rows=int(x.iloc[check].isna().any(axis=1).sum()),
        mean=float(y[check].mean()),
        std=float(y[check].std()),
    )


def fit_all(x, y, binary, train, check, pilot):
    bank, times = {}, {}
    for k in ALL:
        bank[k], times[k] = fit(k, x, y, binary, train, check, pilot)
    return bank, times


def pilot(name, x, y, binary, ordered, ix, units, hashes):
    train, dev = ix[:2]
    predictions, times = fit_all(x, y, binary, train, dev, True)
    _, positions = np.unique(units[dev], return_inverse=True)
    n = len(set(positions))
    rows = [
        [str(i), str(pos * min(n, 12) // n), float(y[i])]
        for i, pos in zip(dev, positions)
    ]
    table = dict(
        goal=name,
        scope="development",
        control="linear",
        metric="log_loss" if binary else "rmse",
        split="ordered" if ordered else "grouped",
        rows=rows,
        predictions={k: v.tolist() for k, v in predictions.items()},
    )
    start = process_time()
    evidence = shortlist.analyze(table)
    return dict(
        profile=profile(x, y, train, dev, units, hashes),
        times=times,
        planning_cpu=process_time() - start,
        evidence=evidence,
    )


def decide(frozen, x, y, binary, ordered, ix, units, hashes):
    evidence = frozen["evidence"]
    train = np.concatenate(ix[:2])
    check, held = ix[2:]
    p, cost = fit_all(x, y, binary, train, check, False)
    validation = candidates(ALL, p, y[check], binary)
    seq = dict(
        fixed=list(FIXED),
        score=evidence["by_loss"],
        pairs=[t["model"] for t in evidence["complementary"]],
        robust=[t["model"] for t in evidence["shortlist"]],
    )

    def choose(pool):
        allowed = set(pool) | {"linear"}
        return min((f for f in validation if allowed.issuperset(f)), key=validation.get)

    # Lock every choice, including the counterfactual random subsets, before any held fit.
    choices = {k: choose(k) for n in (1, 2, 4, 6) for k in combinations(FIXED, n)}
    admitted = [k for k in ALL if k == "linear" or k in seq["robust"][:2]]
    small, extra_cpu = {}, {}
    for k in admitted:
        small[k], extra_cpu[k] = fit(k, x, y, binary, ix[0], check, False)
    earlier = candidates(admitted, small, y[check], binary)
    recent = {k: validation[k] for k in earlier}
    decision = refit_choice.choose(earlier, recent)
    return dict(
        validation_profile=profile(x, y, train, check, units, hashes),
        cpu=cost,
        history_cpu=extra_cpu,
        validation={"+".join(k): v for k, v in validation.items()},
        earlier={"+".join(k): v for k, v in earlier.items()},
        stability={k: "+".join(v) for k, v in decision.items()},
        locked={"+".join(k): "+".join(v) for k, v in choices.items()},
        orders=seq,
    )


def assess(frozen, x, y, binary, ordered, ix, units, hashes):
    refit, held = np.concatenate(ix[:3]), ix[3]
    z, refit_cpu = fit_all(x, y, binary, refit, held, False)
    outer = candidates(ALL, z, y[held], binary)
    return dict(
        **frozen,
        outer_profile=profile(x, y, refit, held, units, hashes),
        refit_cpu=refit_cpu,
        outer={"+".join(k): v for k, v in outer.items()},
    )


def work(spec):
    stage, name, folder, download, frozen = spec
    with threadpool_limits(limits=1):
        inputs = table(folder, name, download)
        result = (
            pilot(name, *inputs)
            if stage == "pilot"
            else (decide if stage == "decide" else assess)(frozen, *inputs)
        )
    return name, result


def version(inputs):
    return dict(
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        inputs=inputs,
        selector=seal.sha(refit_choice.__file__),
        study=seal.sha(__file__),
        planner=seal.sha(shortlist.__file__),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "decide", "assess"])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--expect")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--additional", action="store_true")
    args = parser.parse_args()
    inputs = MORE if args.additional else SOURCES
    if args.jobs < 1 or args.output.exists():
        parser.error("Use a positive job count and a fresh output file")
    records = {}
    pilot_receipt = None
    if args.stage != "pilot":
        if not (args.frozen and args.expect) or args.download:
            parser.error("Use the issued pilot and its receipt with local inputs")
        frozen = seal.load(args.frozen, args.expect)
        expected = "pilot" if args.stage == "decide" else "decide"
        if (
            frozen["stage"] != expected
            or frozen["version"] != version(inputs)
            or set(frozen["tasks"]) != set(inputs)
        ):
            raise ValueError("Changed pilot, task list, code or environment")
        records = frozen["tasks"]
        pilot_receipt = args.expect if args.stage == "decide" else frozen["parent"]
    elif args.frozen or args.expect:
        parser.error("Pilot cannot accept results")
    args.data.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    tasks = [(args.stage, k, args.data, args.download, records.get(k)) for k in inputs]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = dict(pool.map(work, tasks))
    print(
        seal.save(
            args.output,
            dict(
                version=version(inputs),
                pilot_receipt=pilot_receipt,
                stage=args.stage,
                tasks=results,
                seconds=perf_counter() - start,
                parent=args.expect,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
