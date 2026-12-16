"""Reproduce the ETH signed-volume follow-up on previously reviewed observations."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import sys
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ml_system.auto import book, project, trades
from ml_system.auto.seal import load, save, sha

from . import review
from .panel import CARD

BASE = "https://data.binance.vision/data/futures/um/daily/aggTrades/ETHUSDT/"
HERE = Path(__file__).parent
SYMBOL = "ETHUSDT"


def attach(path, tape, dst, dates, download):
    keys = [line.split() for line in (HERE / "trades.sha256").read_text().splitlines()]
    stats = []
    with dst.open("xb") as out:
        writer = None
        try:
            for (expected, filename), date, df in zip(keys, dates, book.sessions(path), strict=True):
                if filename != f"ETHUSDT-aggTrades-{date}.zip":
                    raise ValueError("Wrong trade date or instrument")
                src = tape / filename
                if download and not src.exists():
                    tape.mkdir(exist_ok=True, parents=True)
                    with urlopen(BASE + filename, timeout=120) as f:
                        data = f.read(64 * 1024**2)
                    if sha256(data).hexdigest() != expected:
                        raise ValueError("Unexpected trade archive")
                    src.write_bytes(data)
                if sha(src) != expected:
                    raise ValueError("Unexpected trade archive")
                raw = pd.read_csv(
                    src, usecols=["agg_trade_id", "transact_time", "quantity", "is_buyer_maker"]
                )
                start = int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp() * 1000)
                lag = 250
                df["signed_volume"] = trades.incremental(
                    df, raw, lag_ms=lag, start_ms=start, stop_ms=start + 86400000
                )
                idx = np.searchsorted(raw.transact_time.to_numpy(), df.ms.to_numpy() - lag, side="right")
                used = np.diff(idx, prepend=0)
                used[df.segment.ne(df.segment.shift()).to_numpy()] = 0
                stats.append(
                    dict(
                        date=date,
                        archive=len(raw),
                        joined=int(used.sum()),
                        quote_rows=len(df),
                        nonzero=int(df.signed_volume.ne(0).sum()),
                    )
                )
                table = pa.Table.from_pandas(df, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(out, table.schema)
                writer.write_table(table)
                print(date, len(raw), int(used.sum()), file=sys.stderr, flush=True)
        finally:
            if writer is not None:
                writer.close()
    return stats


def sources():
    return {
        p.name: sha(p)
        for p in (Path(__file__), Path(trades.__file__), HERE / "trades.sha256", HERE / "TRADES.md", CARD)
    }


def freeze(path, tape, root, download):
    control = load(HERE / "results.json", review.RESULT)
    original = control["datasets"]["data"][SYMBOL]
    if sha(path) != original["data"]:
        raise ValueError("Use the original prepared panel or reproduce its data hash first")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = root / "joined.parquet"
    stats = attach(path, tape, data, [x["file"] for x in original["sessions"]], download)
    card = json.loads(CARD.read_bytes())
    baseline = project.freeze(root / "depth", path, card)
    ticket = project.freeze(root / "treatment", data, card)
    matched(
        control["choices"][SYMBOL],
        load(root / "depth/choice.json", baseline)["detail"],
        load(root / "treatment/choice.json", ticket)["detail"],
    )
    print(
        save(
            root / "lock.json",
            dict(source=sources(), control=review.RESULT, baseline=baseline, receipt=ticket, statistics=stats),
        )
    )


def matched(archive, depth, treatment):
    # The published control predates the move count. Require that count to
    # agree across both fresh fits and preserve every historical population.
    for old, new in zip(archive["training"], depth["training"], strict=True):
        if set(new) != set(old) | {"moves"} or any(new[k] != v for k, v in old.items()):
            raise ValueError("Archived training population changed")
        if type(new["moves"]) is not int or not 0 <= new["moves"] <= new["labels"]:
            raise ValueError("Invalid training move count")
    clocks = [r["clocks"] for r in archive["forecasts"]]
    if (
        treatment["training"] != depth["training"]
        or depth["features"] != archive["features"]
        or treatment["features"] != depth["features"] + ["traded"]
        or any([r["clocks"] for r in fit["forecasts"]] != clocks for fit in (depth, treatment))
    ):
        raise ValueError("The matched training data or clocks changed")


def contrast(old, new):
    a = old["sessions"]
    b = new["sessions"]
    rows = []
    for ref, now in zip(a, b, strict=True):
        if any(
            ref[k] != now[k]
            for k in ("matched", "scheduled", "history", "unknown_clock", "insufficient_size")
        ):
            raise ValueError("Coverage changed")
        if any(ref["scores"][k] != now["scores"][k] for k in ("queue", "opposite", "flat", "linear")):
            raise ValueError("A feature-independent control changed")
        before, after = ref["scores"]["tree"], now["scores"]["tree"]
        rows.append(
            dict(
                before=before,
                after=after,
                matched=now["matched"],
                delta=after["net_bps"] - before["net_bps"],
                late_delta=after["late_net_bps"] - before["late_net_bps"],
            )
        )
    if len(rows) != 4:
        raise ValueError("Require the four original periods")
    delta = float(np.mean([r["delta"] for r in rows]))
    late = float(np.mean([r["late_delta"] for r in rows]))
    wins = sum(r["delta"] > 0 for r in rows)
    activity = sum(r["after"]["actions"] for r in rows)
    return dict(
        control=old["scores"]["tree"],
        treatment=new["scores"]["tree"],
        delta=delta,
        late_delta=late,
        positive_files=wins,
        keep=delta > 0 and late > 0 and wins >= 3 and activity >= 100,
        sessions=rows,
    )


def grade(root, expect):
    lock = load(root / "lock.json", expect)
    if sources() != lock["source"] or lock["control"] != review.RESULT:
        raise ValueError("Protocol changed")
    control = load(HERE / "results.json", review.RESULT)
    baseline = load(root / "depth/choice.json", lock["baseline"])
    if baseline["data"] != control["datasets"]["data"][SYMBOL]["data"]:
        raise ValueError("Changed depth control")
    matched(control["choices"][SYMBOL], baseline["detail"],
            load(root / "treatment/choice.json", lock["receipt"])["detail"])
    report = project.verify(
        root / "treatment", root / "joined.parquet", json.loads(CARD.read_bytes()), lock["receipt"]
    )
    paired = contrast(control["audit"][SYMBOL], report["audit"])
    out = dict(
        lock=lock,
        receipt=expect,
        paired=paired,
        selected=report["selected"],
        score=report["score"],
        scores=report["audit"]["scores"],
    )
    result = root / "prints.json"
    if result.exists():
        if json.loads(result.read_bytes()) != out:
            raise ValueError("Replay diverged")
    else:
        save(result, out)
    print(sha(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="stage", required=True)
    f = cmd.add_parser("freeze")
    f.add_argument("path", type=Path)
    f.add_argument("tape", type=Path)
    f.add_argument("root", type=Path)
    f.add_argument("--download", action="store_true")
    g = cmd.add_parser("grade")
    g.add_argument("root", type=Path)
    g.add_argument("--expect", required=True)
    args = vars(cli.parse_args())
    {"freeze": freeze, "grade": grade}[args.pop("stage")](**args)
