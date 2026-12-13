"""An offline, conditional fill-side study. Local CC BY 4.0 partitions only. No account output."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

DATASET = "vgregoire/polymarket-users"
REV = "91ddb961b090de18fd79e79edd8fa15f36ca11b9"
WINDOWS = ("2025-01-06","2025-06-02")


def daily(path, date):
    columns = ["timestamp","taker_address","taker_bought"]
    df = pq.ParquetFile(path).read(columns=columns, use_threads=False).to_pandas()
    if (df.empty or df.isna().any().any() or df.taker_bought.dtype != bool or
            not (df.timestamp.dt.floor("D") == date).all()):
        raise ValueError("Invalid daily partition")
    # Several matches of one order or several trades at one block time are one observation.
    buckets = df.groupby(["taker_address","timestamp"],sort=False).taker_bought.agg(["min","max"]).reset_index()
    pure = buckets[buckets["min"] == buckets["max"]].copy()
    pure["second"] = (pure.timestamp.astype("int64") // 10**9).astype("int64")
    pure["buy"] = pure["min"].astype(int)
    return pure[["taker_address","second","buy"]], dict(rows=len(df), buckets=len(buckets),
        mixed=len(buckets)-len(pure), sha256=sha256(path.read_bytes()).hexdigest())


def histories(times, buy, latency):
    """Previous 1, 4 and 16 known signs and a causal, shrinkage-adjusted long propensity."""
    if latency < 1 or (np.diff(times) <= 0).any():
        raise ValueError("Strictly earlier timestamps required")
    ends = np.searchsorted(times, times-latency, side="right")
    total = np.r_[0, np.cumsum(buy)]
    features = []
    for period in (1,4,16):
        start = np.maximum(0,ends-period)
        features.append((total[ends]-total[start]+.5)/(ends-start+1))
    frequency = (total[ends]+.5)/(ends+1)
    logodds = np.log(frequency/(1-frequency))
    return np.column_stack([logodds,*features])


def scores(y, prob):
    p = np.clip(prob,1e-8,1-1e-8)
    return np.column_stack([-(y*np.log(p)+(1-y)*np.log1p(-p)), (p-y)**2, (p>=.5)==y])


def evaluate(df, cutoff, latency, *, top=100, transfer=None):
    past = df[df.second < cutoff]
    # Tie break is lexical, independent of later activity.
    counts = past.groupby("taker_address",sort=True).size().sort_values(ascending=False,kind="stable")
    selected = counts.head(top)
    batches = []
    for who, rows in df[df.taker_address.isin(selected.index)].groupby("taker_address"):
        ordered = rows.sort_values("second")
        t, y = ordered.second.to_numpy(), ordered.buy.to_numpy()
        fit = t < cutoff
        base = (y[fit].sum()+.5)/(fit.sum()+1)
        # A common embargo makes the entire fitted frequency available even at the longest lag.
        known = fit | (t >= cutoff + 3600)
        batches.append((histories(t,y,latency)[known], y[known], fit[known], base))
    x, y, fit = [np.concatenate([item[k] for item in batches]) for k in range(3)]
    weights = np.concatenate([np.full(len(row),1/mask.sum()) for row,_,mask,_ in batches])
    weights *= fit.sum()/weights[fit].sum()
    model = LogisticRegression(C=1.,max_iter=500).fit(x[fit],y[fit],sample_weight=weights[fit])
    slow = LogisticRegression(C=1.,max_iter=500).fit(x[fit,:1],y[fit],sample_weight=weights[fit])
    equal, pooled, support = [], [], []
    for x, y, fit, base in batches:
        test = ~fit
        if not test.any():
            continue
        p = model.predict_proba(x[test])[:,1]
        slow_p = slow.predict_proba(x[test,:1])[:,1]
        estimates = [np.full(len(p), base), slow_p, p]
        if transfer:
            logit = x[test] @ transfer["coefficients"] + transfer["intercept"]
            estimates.append(1/(1+np.exp(-logit)))
        z = np.stack([scores(y[test], pred) for pred in estimates],axis=1)
        equal.append(z.mean(axis=0))
        pooled.append(z)
        support.append(len(z))
    if len(equal) < 2:
        raise ValueError("Not enough follow-up")
    equal = np.array(equal)
    def contrast(b, a):
        change = equal[:,b,0]-equal[:,a,0]
        boot = np.random.default_rng(4113).choice(change,(3000,len(change))).mean(axis=1)
        return dict(macro_logloss_change=float(change.mean()), accounts_improved=int((change<0).sum()),
                    descriptive_interval=np.quantile(boot,[.025,.975]).tolist())
    return dict(selected=len(selected), retained=len(equal), minimum_fit_count=int(selected.min()),
                fit=int(fit_count(batches)), test=sum(support), largest_share=max(support)/sum(support),
                macro=equal.mean(axis=0).tolist(), pooled=np.concatenate(pooled).mean(axis=0).tolist(),
                against_static=contrast(2,0), against_rolling=contrast(2,1),
                transferred_vs_rolling=contrast(3,1) if transfer else None,
                intercept=float(model.intercept_[0]), coefficients=model.coef_[0].tolist())


def fit_count(batches):
    return sum(mask.sum() for _,_,mask,_ in batches)


def week(folder, start, transfer=None):
    times = pd.date_range(start, periods=7, tz="UTC")
    days = [daily(folder/f"pm{t.date()}.parquet",t) for t in times]
    df = pd.concat([d for d,_ in days],ignore_index=True)
    split = int(times[3].timestamp())
    return dict(days={str(t.date()):row[1] for t,row in zip(times,days,strict=True)},
                delay_seconds={str(d):evaluate(df,split,d,transfer=transfer["delay_seconds"][str(d)] if transfer else None) for d in (1,60,3600)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    source = week(args.folder, WINDOWS[0])
    result = dict(dataset=DATASET, revision=REV, credit="Akey, Grégoire, Harvie & Martineau, 2026. CC BY 4.0",
                  change="Aggregated into homogeneous wallet and timestamp observations",
                  columns=["logloss","brier","accuracy"], models=["past_frequency","rolling_only","recent_history","january_coefficients_if_available"],
                  windows={WINDOWS[0]:source, WINDOWS[1]:week(args.folder,WINDOWS[1],source)})
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
