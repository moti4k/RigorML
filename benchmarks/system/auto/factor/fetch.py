"""Fetch only the 40 fixed public OHLCV files and verify their published digests."""

import hashlib
import json
from pathlib import Path
import subprocess

SYMBOLS = "BTC ETH BNB XRP LTC ADA LINK DOGE DOT TRX".split()
YEARS = (2023, 2024, 2025, 2026)


def download(url, dest):
    if not dest.exists():
        part = dest.with_suffix(dest.suffix + ".tmp")
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "30", "--retry", "2", url, "-o", str(part)],
            check=True,
        )
        part.rename(dest)


def get(root):
    root.mkdir(exist_ok=True, parents=True)
    records = {}
    for year in YEARS:
        for name in SYMBOLS:
            pair = name + "USDT"
            key = f"{pair}-1h-{year}-09.zip"
            url = (
                f"https://data.binance.vision/data/spot/monthly/klines/{pair}/1h/{key}"
            )
            for suffix in [".CHECKSUM", ""]:
                download(url + suffix, root / (key + suffix))
            digest = hashlib.sha256((root / key).read_bytes()).hexdigest()
            if (root / (key + ".CHECKSUM")).read_text().split()[0] != digest:
                raise ValueError(f"Checksum failed: {key}")
            records[key] = dict(sha256=digest, url=url)
            print(key, flush=True)
    return records


if __name__ == "__main__":
    Path("files.json").write_text(json.dumps(get(Path("raw")), indent=2) + "\n")
