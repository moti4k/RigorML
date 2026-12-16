"""Chronological receipt stress, including one previously unused instrument."""

from argparse import ArgumentParser
from datetime import date
from pathlib import Path
from threadpoolctl import threadpool_limits

from ml_system.auto import arrival, seal
from . import prepare


def run(folder):
    files = prepare.sources()
    files.update(
        {
            f: h
            for h, f in [
                line.split()
                for line in (prepare.HERE / "extra.sha256").read_text().splitlines()
            ]
        }
    )
    panels = {}
    for asset in (*prepare.ASSETS, "SOLUSDT"):
        days = []
        for m in prepare.MONTHS:
            start = (date(2026, m, 1) - date(1970, 1, 1)).days * 86400 * 1_000_000
            pair = []
            for venue in prepare.VENUES:
                name = prepare.filename(m, asset, venue, "trades")
                if seal.sha(folder / name) != files[name]:
                    raise ValueError(f"Unverified feed {name}")
                pair.append(arrival.load(folder / name, start))
            days.append(pair)
        results = arrival.analyze(days[:2], days[2:])
        panels[asset] = dict(zip(prepare.VENUES, (results["first"], results["second"])))
    return dict(
        panels=panels,
        code={
            Path(p).name: seal.sha(p)
            for p in (
                arrival.__file__,
                __file__,
                prepare.h.__file__,
                prepare.v.__file__,
                prepare.__file__,
                prepare.HERE / "CLOCKS.md",
                prepare.HERE / "extra.sha256",
                prepare.HERE / "files.sha256",
            )
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(seal.save(args.output, run(args.folder)))
