"""Frozen week-to-week transport of conditional fill direction. No addresses are exported."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss

from ..flow_control import SignLogit
from ..flow_download import fetch
from ..flow_grid import grid
from ..flow_replay import daily
from ml_system.studio.runtime import emit

HERE = Path(__file__).parent
FILES = json.loads((HERE / "partitions.json").read_text())
NAMES = ("frequency", "sign-logit", "tree", "clock-contrasts")


def week(folder, dates):
    parts = []
    volume = 0
    for i, dt in enumerate(dates):
        frame, stats = daily(folder / f"pm{dt}.parquet", pd.Timestamp(dt, tz="UTC"))
        if stats["sha256"] != FILES[dt]:
            raise ValueError(f"Different partition {dt}")
        volume += stats["rows"]
        if i < 3:
            parts.append(frame)
            if i == 2:
                past = pd.concat(parts)
                cohort = past.groupby("taker_address").size().sort_values(
                    ascending=False, kind="stable").head(30).index
                parts = [past[past.taker_address.isin(cohort)]]
        else:
            parts.append(frame[frame.taker_address.isin(cohort)])
    tape = pd.concat(parts).sort_values("second")
    clock = int(pd.Timestamp(dates[3], tz="UTC").timestamp())+np.arange(384)*900
    frames = [grid(g.second.to_numpy(),g.buy.to_numpy(),clock) for _,g in tape.groupby("taker_address")]
    table = pd.concat(frames,ignore_index=True).sort_values(["decision","total"])
    table["day"] = (table.decision-clock[0])//86400
    return table, volume


def features(frame, contrasts):
    x = frame.drop(columns=["decision","label_end","buy","day"])
    if contrasts:
        for count, seconds in [(4,300),(16,3600),(256,86400)]:
            delta = x[f"buy_share_{count}"]-x[f"buy_share_{seconds}s"]
            x[f"contrast_{count}"] = delta
            x[f"active_{count}"] = delta*np.minimum(1,x[f"activity_{seconds}s"]/count)
    return x


def fit(train):
    models = {"sign-logit": SignLogit().fit(train, train.buy)}
    for name in NAMES[2:]:
        models[name] = HistGradientBoostingClassifier(
            max_iter=80, max_leaf_nodes=15, learning_rate=.06, l2_regularization=1.,
            early_stopping=False, random_state=170).fit(features(train,name==NAMES[3]), train.buy)
    return models


def evaluate(models, frame):
    forecasts = {"frequency":frame.frequency.to_numpy()}
    for name,est in models.items():
        x = frame if name=="sign-logit" else features(frame,name==NAMES[3])
        forecasts[name] = est.predict_proba(x)[:,1]
    return {name:dict(log_loss=float(log_loss(frame.buy,p,labels=[0,1])),
                      brier=float(brier_score_loss(frame.buy,p)),
                      by_day=[float(log_loss(g.buy,p[frame.day.to_numpy()==k],labels=[0,1]))
                              for k,g in frame.groupby("day")],
                      predictions=sha256(np.round(p,10).astype("<f8").tobytes()).hexdigest())
            for name,p in forecasts.items()}


def freeze(folder):
    table, volume = week(folder,sorted(FILES)[:7])
    train, check = table[table.day<3],table[table.day==3]
    if train.label_end.max()>check.decision.min():
        raise ValueError("Overlapping train horizons")
    scores = evaluate(fit(train),check)
    for i,k in enumerate(NAMES):
        emit(i,"log_loss",scores[k]["log_loss"],stage="Development")
    return dict(schema="rigorml.flow/1",implementation=sha256(Path(__file__).read_bytes()).hexdigest(),
                inputs=FILES,rows=len(table),source_rows=volume,check_rows=len(check),
                selected=min(NAMES,key=lambda k:scores[k]["log_loss"]),development=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("fetch","freeze","grade"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--expect")
    args = parser.parse_args()
    folder = args.folder
    if args.action == "fetch":
        folder.mkdir(parents=True,exist_ok=True)
        for day,digest in FILES.items():
            fetch(folder,day,digest)
        return
    receipt = folder/"choice.json"
    if args.action=="freeze":
        record = freeze(folder)
        with receipt.open("x") as f:
            json.dump(record,f,sort_keys=True,allow_nan=False)
        print(sha256(receipt.read_bytes()).hexdigest())
        return
    if not args.expect or sha256(receipt.read_bytes()).hexdigest()!=args.expect:
        parser.error("Supply the saved decision hash")
    locked = json.loads(receipt.read_bytes())
    if freeze(folder)!=locked:
        raise ValueError("Cannot reproduce first week")
    full,_ = week(folder,sorted(FILES)[:7])
    models = fit(full)
    held, volume = week(folder,sorted(FILES)[7:])
    scores = evaluate(models,held)
    output = dict(choice=locked,receipt=args.expect,held_rows=len(held),held_source_rows=volume,
                  held_days=sorted(FILES)[-4:],audit=scores)
    print(json.dumps(output,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
