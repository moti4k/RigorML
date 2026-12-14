"""Cache discovery packets locally. Nothing here opens a score on check or audit."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
from .data import SOURCES, prepare
from ml_system.arena.discovery import start


def packet(job):
    raw, n = job
    d, domain = prepare(raw, n)
    p = start(d, domain, family=n, period=4 if n == "UKgas" else 12)
    return p["packet"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("wave", choices=["pilot", "confirm"])
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    names = [n for n, row in SOURCES.items() if row["wave"] == a.wave]
    with ProcessPoolExecutor(a.workers) as pool:
        packets = dict(zip(names, pool.map(packet, [(a.raw, n) for n in names]), strict=True))
    with a.out.open("x") as f:
        json.dump(packets, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
