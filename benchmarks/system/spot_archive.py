"""Checked Binance spot daily OHLCV, for the trading studies."""
import calendar
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import math
import time
from urllib.error import URLError
from urllib.request import urlopen
import zipfile

ROOT = "https://data.binance.vision/data/spot/monthly/klines"
SYMBOLS = ("BTC", "ETH", "BNB", "XRP", "LTC", "SOL")


def digest(data):
    return sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def fetch(url, limit):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as reply:
                data = reply.read(limit + 1)
            if len(data) > limit:
                raise ValueError("Unexpected download size")
            return data
        except (URLError, TimeoutError) as error:
            if attempt == 2 or getattr(error, "code", 500) in (403, 404, 429):
                raise
            time.sleep(2 ** attempt)


def retrieve(base, files):
    base.mkdir(exist_ok=True, parents=True)

    def one(spec):
        asset, _, name = spec
        url = f"{ROOT}/{asset}USDT/1d/{name}"
        file = base / name
        checksum = base / (name + ".CHECKSUM")
        if not checksum.exists():
            checksum.write_bytes(fetch(url + ".CHECKSUM", 512))
        data = file.read_bytes() if file.exists() else fetch(url, 65536)
        if digest(data) != checksum.read_text().split()[0]:
            raise ValueError(f"Bad publisher checksum for {name}")
        if not file.exists():
            file.write_bytes(data)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, files))


def candles(base, files):
    data = {}
    hashes = {}
    for asset, month, name in files:
        data.setdefault(asset, {})
        year = int(name.split("-")[2])
        scale = 1_000_000 if year >= 2025 else 1000
        raw = (base / name).read_bytes()
        hashes[name] = digest(raw)
        if hashes[name] != (base / (name + ".CHECKSUM")).read_text().split()[0]:
            raise ValueError(f"Checksum mismatch {name}")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            info, = z.infolist()
            if info.file_size > 65536 or info.filename != name.replace(".zip", ".csv"):
                raise ValueError(name)
            lines = z.read(info).decode("ascii").splitlines()
        days = range(1, calendar.monthrange(year, month)[1] + 1)
        for day, row in zip(days, csv.reader(lines), strict=True):
            start = datetime(year, month, day, tzinfo=timezone.utc)
            ts = int(start.timestamp()) * scale
            o, h, low, price, vol = map(float, row[1:6])
            if (int(row[0]) != ts or int(row[6]) != ts + 86_400 * scale - 1
                    or not (0 < low <= min(o, price) <= max(o, price) <= h)
                    or not all(math.isfinite(x) and x > 0 for x in (o, h, low, price, vol))):
                raise ValueError(f"Bad UTC bar in {name}")
            data[asset][start.date()] = (o, h, low, price, vol)
    return data, hashes
