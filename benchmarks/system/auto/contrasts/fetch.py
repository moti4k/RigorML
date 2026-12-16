"""Fetch June as a separate sample. Only retrieve checksums and data archives."""

from pathlib import Path
import sys
import json
from concurrent.futures import ThreadPoolExecutor
from ml_system.auto.seal import sha
from ..factor.fetch import YEARS, SYMBOLS, download


def get(root):
    root.mkdir(exist_ok=True, parents=True)

    def one(spec):
        ticker, year = spec
        symbol = ticker + "USDT"
        name = f"{symbol}-1h-{year}-06.zip"
        url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/1h/{name}"
        for suffix in [".CHECKSUM", ""]:
            download(url + suffix, root / (name + suffix))
        digest = sha(root / name)
        if digest != (root / (name + ".CHECKSUM")).read_text().split()[0]:
            raise ValueError(f"Checksum mismatch {name}")
        return name, dict(sha256=digest, url=url)

    with ThreadPoolExecutor(max_workers=3) as pool:
        return dict(pool.map(one, [(s, y) for y in YEARS for s in SYMBOLS]))


if __name__ == "__main__":
    print(json.dumps(get(Path(sys.argv[1])), indent=2, sort_keys=True))
