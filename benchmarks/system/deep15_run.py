"""Lock all search and check decisions first. Score the untouched parts in a separate invocation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from ml_system.deep_eda.checks import held_tests
from ml_system.deep_eda.design import Contract, Design
from ml_system.deep_eda.encoding import Encoding, losses, predict, score
from ml_system.deep_eda.engine import _screen, _select
from ml_system.deep_eda.search import Blocks, Term
from ml_system.deep_eda.signals import describe
from ml_system.idea_memory import fingerprint

BASE = Path(__file__).parent
OUTPUT = BASE / "deep15"


def read(rel):
    return json.loads((BASE/rel).read_text())


PROTOCOL = read("deep15/protocol.json")


def registry():
    records = {name: ("classification", sig) for f in PROTOCOL["classification"]
               for name, sig in read(f)["sources"].items()}
    records.update({name: ("regression", sig) for name, sig in read(PROTOCOL["regression"]).items()})
    return records


def dataset(name, seed, raw):
    task, signature = registry()[name]
    f = raw/f"{name}.tsv.gz"
    if not f.exists():
        commit = read("priority/protocol.json")["pmlb"]
        url = f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/{commit}/datasets/{name}/{f.name}"
        with urlopen(url, timeout=60) as response:
            data = response.read(32*1024**2)
        if sha256(data).hexdigest() != signature:
            raise ValueError(f"{name} download changed")
        # Two seeds may request the same missing archive concurrently. Expose a complete file once.
        with TemporaryDirectory(dir=raw) as tmp:
            candidate = Path(tmp)/f.name
            candidate.write_bytes(data)
            try:
                f.hardlink_to(candidate)
            except FileExistsError:
                pass
    if sha256(f.read_bytes()).hexdigest() != signature:
        raise ValueError(f"{name} archive changed")
    df = pd.read_csv(f, sep="\t").drop(columns=["Text", "Counter", "phone number"], errors="ignore")
    n = PROTOCOL["row_cap"]
    if len(df) > n:
        idx = np.random.default_rng(PROTOCOL["sample_seed"]).choice(len(df), n, replace=False)
        df = df.iloc[np.sort(idx)]
    return Design(df, Contract("target", task, "iid", seed=seed, margin=PROTOCOL["margin"]))


def random_choices(d, blocks, picks):
    rng = np.random.default_rng(d.spec.seed+1000)
    fields = blocks.enc.fields
    keys = sorted(fields)
    options = dict(curve=[(k,) for k in keys if fields[k].numeric and fields[k].unique > 2],
                   missing=[(k,) for k in keys if fields[k].missing[d.val].any()],
                   interaction=list(combinations(keys, 2)), regime=[()])
    rows = []
    for kind in sorted(term.kind for term, _ in picks):
        choices = options[kind]
        rows.append((Term(kind, choices[int(rng.integers(len(choices)))]), {}))
    return rows


def decision(d):
    # Labels in audit are inaccessible to all ranking functions after the class coverage check.
    d.y = d.y.copy()
    d.y[d.audit] = 0
    d.response[d.audit] = 0.
    r, blocks, picks, regions, _, _ = _screen(d, None)
    reference = losses(d, d.check, predict(d, blocks.enc, d.search, d.check))
    p, adj, _ = held_tests(d, blocks, picks, regions, reference)
    choices = {"fixed": None}
    matches = []
    for arm, menu in [("screened", picks), ("random", random_choices(d, blocks, picks))]:
        record = {"terms": []}
        probs = (p, adj) if arm == "screened" else ([None]*len(menu), [None]*len(menu))
        idx = _select(d, record, blocks, menu, reference, *probs, False)
        terms = record["terms"]
        choices[arm] = terms[idx]["title"] if idx is not None and terms[idx]["eligible"] else None
        if arm == "screened":
            valid = [t for t in terms if (t["check_gain"] or 0.) > d.spec.margin
                     and (t.get("gain_over_additive", 1.) or 0.) > d.spec.margin]
            choices["unchecked"] = max(valid, key=lambda t: t["check_gain"])["title"] if valid else None
        matches.append({"arm": arm, "terms": terms})
    return dict(search_sha256=r["search_sha256"], layout=d.roles, control=score(d, reference),
                choices=choices, menus=matches)


def grade(d, frozen):
    enc = Encoding(d, d.search)
    _, clusters = describe(d, enc)
    blocks = Blocks(d, enc, clusters)
    terms = {t["title"]: Term(t["kind"], tuple(t["fields"]), t["lag"])
             for menu in frozen["menus"] for t in menu["terms"]}
    scores = {}
    for arm, title in frozen["choices"].items():
        extra = blocks.matrix(terms[title]) if title else None
        after = predict(d, enc, d.search, d.audit, extra)
        scores[arm] = score(d, losses(d, d.audit, after))
    return dict(scores=scores, decision=fingerprint(frozen))


def run(job):
    name, seed, raw, frozen = job
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            d = dataset(name, seed, raw)
            return decision(d) if frozen is None else grade(d, frozen)
        except (ValueError, ConvergenceWarning) as exc:
            if "archive changed" in str(exc) or "download changed" in str(exc) or frozen is not None:
                raise
            return dict(invalid=str(exc)[:180])


def summary(seal, grades):
    names = registry()
    if set(seal) != set(names) or set(grades) != set(names):
        raise ValueError("Incomplete panel")
    complete, excluded = {}, {}
    arms = list(PROTOCOL["arms"])
    switches = dict.fromkeys(arms, 0)
    for name in sorted(names):
        changes, counts = [], []
        for seed in map(str, PROTOCOL["seeds"]):
            trial = seal[name][seed]
            if "invalid" in trial:
                excluded[name] = trial["invalid"]
                continue
            row = grades[name][seed]
            if row["decision"] != fingerprint(trial) or set(row["scores"]) != set(arms):
                raise ValueError("Mismatched decision")
            values = row["scores"]
            if any(not np.isfinite(v) or v < 0 for v in values.values()):
                raise ValueError("Invalid loss")
            if values["fixed"] <= 1e-14:
                excluded[name] = "Zero reference loss"
                continue
            if any(not trial["choices"][k] and values[k] != values["fixed"] for k in arms):
                raise ValueError("A retained model changed")
            changes.append([100*(1-values[k]/values["fixed"]) for k in arms])
            counts.append([int(bool(trial["choices"][k])) for k in arms])
        if name not in excluded:
            complete[name] = dict(zip(arms, np.mean(changes, axis=0).tolist()))
            for arm, n in zip(arms, np.sum(counts, axis=0)):
                switches[arm] += int(n)
    pairs = {}
    for group in ("all", "classification", "regression"):
        rows = [v for k, v in complete.items() if group == "all" or names[k][0] == group]
        if not rows:
            continue
        ix = np.random.default_rng(150).integers(0, len(rows), size=(20000, len(rows)))
        for comparator in ["fixed", "random", "unchecked"]:
            delta = np.array([r["screened"]-r[comparator] for r in rows])
            pairs[f"{group} vs {comparator}"] = dict(mean=round(float(delta.mean()), 5),
                median=round(float(np.median(delta)), 5), ci=np.quantile(delta[ix].mean(1), [.025, .975]).round(5).tolist(),
                higher=int(sum(delta>0)), equal=int(sum(delta==0)), lower=int(sum(delta<0)))
    return dict(included=len(complete), excluded=excluded, pairs=pairs, switches=switches,
                gains={k:{a:round(v, 7) for a,v in r.items()} for k,r in complete.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "grade", "summary"])
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    frozen = None if a.stage == "freeze" else json.loads((a.out/"freeze.json").read_text())
    if a.stage == "summary":
        result = summary(frozen, json.loads((a.out/"grade.json").read_text()))
    else:
        if not a.raw:
            parser.error("Provide the raw archive directory with --raw")
        a.raw.mkdir(exist_ok=True, parents=True)
        result = {k:{} for k in sorted(registry())}
        jobs = []
        for name in result:
            for seed in PROTOCOL["seeds"]:
                lock = None if frozen is None else frozen[name][str(seed)]
                if lock and "invalid" in lock:
                    result[name][str(seed)] = lock
                else:
                    jobs.append((name, seed, a.raw, lock))
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for job, answer in zip(jobs, pool.map(run, jobs), strict=True):
                result[job[0]][str(job[1])] = answer
    with (a.out/(a.stage+".json")).open("x") as file:
        json.dump(result, file, allow_nan=False, sort_keys=True, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
