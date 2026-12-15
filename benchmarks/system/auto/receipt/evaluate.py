"""Reproduce the two-clock quote study on eight independent input files."""

import argparse
import json
from pathlib import Path
from statistics import mean
from urllib.request import urlopen
from ml_system.auto import receipt_clock
from ml_system.auto.seal import sha, save

ROOT = Path(__file__).parent
SYMBOLS = ("BTCUSDT", "ETHUSDT")
DATES = [f"2026-{m:02d}-01" for m in range(5, 9)]


def inputs(folder, download):
    hashes = {k: h for h, k in (r.split() for r in (ROOT / "files.sha256").read_text().splitlines())}
    names = [(s, d, s + "_" + d + ".csv.gz") for s in SYMBOLS for d in DATES]
    if set(hashes) != {k for _, _, k in names}:
        raise ValueError("Unexpected panel")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for symbol, date, name in names:
        dest = folder / name
        if not dest.exists() and download:
            url = f"https://datasets.tardis.dev/v1/binance-futures/book_snapshot_5/{date.replace('-', '/')}/{symbol}.csv.gz"
            with urlopen(url, timeout=100) as stream:
                raw = stream.read(100_000_000)
            from hashlib import sha256

            if sha256(raw).hexdigest() != hashes[name]:
                raise ValueError(f"Unverified download {name}")
            with dest.open("xb") as disk:
                disk.write(raw)
        if sha(dest) != hashes[name]:
            raise ValueError(f"Unverified file {name}")
    return names


def summarize(rows):
    if set(rows) != {s + "_" + d + ".csv.gz" for s in SYMBOLS for d in DATES}:
        raise ValueError("Incomplete panel")
    values = list(rows.values())
    fields = ("net_bps", "late_net_bps", "mid_bps", "gross_bps", "stress_bps")
    data = {
        name: {k: mean(r["scores"][name][k] for r in values) for k in fields} for name in values[0]["scores"]
    }
    for name in data:
        data[name]["positive_files"] = sum(r["scores"][name]["net_bps"] > 0 for r in values)
        for k in ("actions", "unresolved"):
            data[name][k] = sum(r["scores"][name][k] for r in values)
    return dict(
        counts={
            k: sum(r[k] for r in values)
            for k in (
                "rows",
                "scheduled",
                "event_history",
                "receipt_history",
                "common_history",
                "not_arrived",
                "action_disagreements",
                "matched",
                "negative_delays",
            )
        },
        means=data,
        by_asset={
            s: mean(r["scores"]["received"]["net_bps"] for name, r in rows.items() if name.startswith(s))
            for s in SYMBOLS
        },
        positive_everywhere=data["received"]["positive_files"] == len(rows),
    )


def design():
    return {
        f.name: sha(f)
        for f in [ROOT / "PROTOCOL.md", ROOT / "files.sha256", Path(receipt_clock.__file__), Path(__file__)]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.folder and args.output:
        src = design()
        jobs = inputs(args.folder, args.download)
        rows = {}
        for symbol, date, name in jobs:
            rows[name] = receipt_clock.read(args.folder / name, symbol, date)
            print(name, rows[name]["matched"], flush=True)
        inputs(args.folder, False)
        if design() != src:
            raise ValueError("Evaluator changed")
        output = summarize(rows)
        print(save(args.output, dict(design=src, rows=rows, summary=output)))
    elif args.folder or args.output or args.download:
        parser.error("Supply both input folder and new output path")
    else:
        stored = json.loads((ROOT / "results.json").read_bytes())
        output = summarize(stored["rows"])
        if output != stored["summary"] or stored["design"] != design():
            raise ValueError("Mismatched study")
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
