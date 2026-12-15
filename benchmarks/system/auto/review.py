"""Verify the frozen public panel before rendering its chart. Standard library only."""

from hashlib import sha256
import json
from pathlib import Path

from ml_system.auto.seal import encode

RESULT = "fd4023acb689a0baa1733975fcb414eddf5309ee582b28d56624a837533879a5"


def chart():
    path = Path(__file__).with_name("results.json")
    data = path.read_bytes()
    if sha256(data).hexdigest() != RESULT:
        raise ValueError("Unexpected depth audit")
    result = summarize(json.loads(data))
    file = path.with_name("prints.json").read_bytes()
    if sha256(file).hexdigest() != "31430278823f7d3365b3a59841044d6f924418db453755b2a6f36a7de4bf611b":
        raise ValueError("Unexpected trade study")
    record = json.loads(file)
    if (
        record["lock"]["control"] != RESULT
        or sha256(encode(record["lock"])).hexdigest() != record["receipt"]
    ):
        raise ValueError("Trade comparison receipt mismatch")
    paired = record["paired"]
    result["prints"] = dict(
        joined=sum(r["joined"] for r in record["lock"]["statistics"]),
        selected=record["selected"],
        before=paired["control"],
        after=paired["treatment"],
        delta=paired["delta"],
        late=paired["late_delta"],
        wins=paired["positive_files"],
        daily=[[s[k]["net_bps"] for k in ("before", "after")] for s in paired["sessions"]],
    )
    return result


def summarize(row):
    def digest(x):
        return sha256(encode(x)).hexdigest()

    manifest = row["manifest"]
    if digest(manifest) != row["protocol"] or digest(row["datasets"]) != manifest["datasets"]:
        raise ValueError("Panel protocol mismatch")
    sources = row["datasets"]["data"]
    if not (
        sorted(sources)
        == sorted(row["choices"])
        == sorted(row["audit"])
        == sorted(manifest["locks"])
        == ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]
    ):
        raise ValueError("Unexpected panel")
    output = []
    for symbol in sorted(sources):
        c = row["choices"][symbol]
        if digest(c) != manifest["locks"][symbol]:
            raise ValueError("Changed development choice")
        a = row["audit"][symbol]
        days = a["sessions"]
        if len(days) != 4 or any(
            sum(d[k] for d in days) != a[k] for k in ("matched", "history", "scheduled")
        ):
            raise ValueError("Unexpected session coverage")
        phases = ("midpoint_bps", "gross_bps", "net_bps", "late_net_bps")
        values = [a["scores"]["queue"][k] for k in phases]
        if any(
            abs(sum(d["scores"]["queue"][k] for d in days) / 4 - v) > 1e-10
            for k, v in zip(phases, values, strict=True)
        ):
            raise ValueError("Wrong per-session weighting")
        output.append(
            dict(
                symbol=symbol[:3],
                chosen=c["selected"],
                matched=a["matched"],
                history=a["history"],
                scheduled=a["scheduled"],
                actions=a["scores"]["queue"]["actions"],
                unresolved=a["scores"]["queue"]["unresolved"],
                values=values,
                daily=[d["scores"]["queue"]["net_bps"] for d in days],
            )
        )
    return dict(rows=output, receipt=row["protocol"])
