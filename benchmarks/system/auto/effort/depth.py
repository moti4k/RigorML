"""Fixed market extension. Compare every recipe and abstention on the same nine sessions."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
from time import monotonic, process_time

from .. import panel
from ml_system.auto import market
from ml_system.auto.seal import load, save, sha, source


def stamp(root):
    data = root / "datasets.json"
    if json.loads(data.read_bytes())["inputs"] != panel.inputs():
        raise ValueError("Panel protocol changed")
    return dict(data=sha(data), code=sha(__file__), core=source())


def compare(args):
    root, symbol, mode, expect = args
    data = root / f"{symbol}.parquet"
    if sha(data) != json.loads((root / "datasets.json").read_bytes())["data"][symbol]["data"]:
        raise ValueError("Wrong transaction stream")
    run = root / f"{symbol}-{mode}"
    card = json.loads(panel.CARD.read_bytes())
    cfg = card["contract"]
    if not expect:
        run.mkdir()
    start = process_time()
    choice = market.freeze(run, data, cfg, lambda *_: None, monotonic() + card["seconds"],
                           replay=bool(expect), effort=mode)
    if not expect:
        return save(run / "lock.json", dict(choice=choice, cpu=process_time()-start,
                                            archive=sha(run / "actions.npz")))
    record = load(run / "lock.json", expect)
    if record["choice"] != choice or record["archive"] != sha(run / "actions.npz"):
        raise ValueError("Reproduction failed")
    audit = market.grade(run, data, cfg, choice)
    return dict(symbol=symbol, mode=mode, windows=choice["windows"], scheduled=audit["scheduled"],
                selected=choice["selected"], matched=audit["matched"], scores=audit["scores"],
                cpu=record["cpu"], inference=audit["inference"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "assess"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--expect")
    args = cli.parse_args()
    root = args.root
    before = stamp(root)
    cases = [(s, mode) for s in panel.SYMBOLS for mode in ("card", "quality")]
    frozen = root / "market.json"
    if args.action == "assess":
        doc = load(frozen, args.expect)
        if doc["source"] != before or not all(doc["locks"]) or len(doc["locks"]) != len(cases):
            raise ValueError("Invalid manifest")
        locks = doc["locks"]
    else:
        locks = [None] * len(cases)
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(compare, [(root, *case, receipt) for case, receipt in zip(cases, locks)]))
    if stamp(root) != before:
        raise ValueError("Changed benchmark")
    if args.action == "freeze":
        print(save(frozen, dict(source=before, locks=results)))
    else:
        print(save(root / "market-scores.json", dict(receipt=args.expect, cases=results)))
        for item in results:
            print(item["symbol"], item["mode"], item["matched"], item["selected"],
                  round(item["scores"]["average"]["net_bps"], 5))
