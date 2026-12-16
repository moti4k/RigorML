"""Public monthly mark and funding archives. Verify source checksums before reading."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import subprocess
import time
from ..factor.fetch import download

EVENTS = {
    "WAVES": "2024-06-11",
    "RNDR": "2024-07-16",
    "FTM": "2025-01-06",
    "EOS": "2025-05-21",
}
PEERS = "APT ARB ATOM AVAX BCH ETC FIL NEAR OP".split()


def sources():
    base = "https://data.binance.vision/data/futures/um/monthly"
    for exit_name, day in EVENTS.items():
        for name in sorted(PEERS + [exit_name]):
            s = name + "USDT"
            yield f"{base}/markPriceKlines/{s}/1h/{s}-1h-{day[:7]}.zip"
            yield f"{base}/fundingRate/{s}/{s}-fundingRate-{day[:7]}.zip"


def fetch(root, url):
    file = root / url.split("/")[-1]
    pin = file.with_suffix(".zip.CHECKSUM")
    for attempt in range(4):
        try:
            download(url + ".CHECKSUM", pin)
            download(url, file)
            break
        except subprocess.CalledProcessError as e:
            if attempt == 3 or e.returncode not in (7, 28, 35, 52, 55, 56):
                raise
            time.sleep(2**attempt)
    v = sha256(file.read_bytes()).hexdigest()
    if v != pin.read_text().split()[0]:
        raise ValueError(f"Bad download {file.name}")
    return f"{v}  {file.name}"


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(3) as pool:
        for record in pool.map(lambda url: fetch(root, url), sources()):
            print(record, flush=True)


def tape(root):
    root.mkdir(exist_ok=True, parents=True)
    for name, day in EVENTS.items():
        s = name + "USDT"
        yield fetch(
            root,
            f"https://data.binance.vision/data/futures/um/monthly/klines/{s}/1h/{s}-1h-{day[:7]}.zip",
        )
    for name, day in EVENTS.items():
        s = name + "USDT"
        for kind in ("trades", "aggTrades"):
            yield fetch(
                root,
                f"https://data.binance.vision/data/futures/um/daily/{kind}/{s}/{s}-{kind}-{day}.zip",
            )
