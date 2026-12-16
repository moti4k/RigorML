"""Public historical metadata and prices only. Cache responses for offline replay."""

import datetime as dt
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import sleep
from urllib.parse import urlencode

K = "https://external-api.kalshi.com/trade-api/v2/markets"
P = "https://gamma-api.polymarket.com/markets"
H = "https://data-api.polymarket.com/v2/prices-history"
DATES = (
    "2026-11-19",
    "2026-11-22",
    "2026-11-25",
    "2026-11-28",
    "2026-12-02",
    "2026-12-05",
    "2026-12-08",
    "2026-12-11",
)


def times(date):
    start = int(dt.datetime.fromisoformat(date + "T00:00:00+00:00").timestamp())
    return list(range(start, start + 86400, 1800))


def slug(t):
    return "btc-updown-15m-" + str(t)


def get(root, name, host, **params):
    path = root / (name + ".json")
    if not path.exists():
        url = host + "?" + urlencode(params, doseq=True)
        for wait in (0.08, 2, 8):
            sleep(wait)
            ans = subprocess.run(
                ["curl", "-fsS", "--max-time", "18", url], capture_output=True
            )
            if ans.returncode == 0:
                obj = json.loads(ans.stdout)
                if isinstance(obj, dict) and ("error" in obj or "code" in obj):
                    raise ValueError(f"{name}: API returned an error")
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(ans.stdout)
                tmp.replace(path)
                break
        else:
            raise OSError("Unresolved request, rerun with the same cache: " + name)
    return json.loads(path.read_bytes())


def up(m):
    labels = json.loads(m["outcomes"])
    tokens = json.loads(m["clobTokenIds"])
    if sorted(labels) != ["Down", "Up"] or len(set(tokens)) != 2 or len(tokens) != 2:
        raise ValueError("Unexpected token layout")
    return tokens[labels.index("Up")]


def groups(date):
    ts = times(date)
    for i in range(0, len(ts), 12):
        yield date + "-" + str(i), ts[i : i + 12]


def fetch(root):
    root.mkdir(exist_ok=True, parents=True)
    for day in DATES:
        ts = times(day)
        meta = get(
            root,
            "k-" + day,
            K,
            series_ticker="KXBTC15M",
            min_close_ts=ts[0] + 899,
            max_close_ts=ts[-1] + 901,
            limit=200,
        )
        if meta.get("cursor"):
            raise ValueError("Kalshi metadata page incomplete")
        for group, keys in groups(day):
            ids = [
                m["ticker"]
                for m in meta["markets"]
                if int(dt.datetime.fromisoformat(m["open_time"]).timestamp()) in keys
            ]
            if ids:
                get(
                    root,
                    "c-" + group,
                    K + "/candlesticks",
                    market_tickers=",".join(ids),
                    start_ts=keys[0],
                    end_ts=keys[-1] + 900,
                    period_interval=1,
                )
            pm = get(
                root,
                "p-" + group,
                P,
                closed="true",
                limit=50,
                slug=[slug(t) for t in keys],
            )
            print(group, len(ids), len(pm), flush=True)
            for m in pm:
                t = int(m["slug"].split("-")[-1])
                if t not in keys or slug(t) != m["slug"]:
                    raise ValueError("Unexpected market in batch")
                get(
                    root,
                    "h-" + str(t),
                    H,
                    token_id=up(m),
                    start=t,
                    end=t + 900,
                    bucket_seconds=300,
                )
    pins = {
        f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(root.glob("*.json"))
    }
    Path("raw-hashes.json").write_text(json.dumps(pins, indent=2) + "\n")


if __name__ == "__main__":
    fetch(Path("raw"))
