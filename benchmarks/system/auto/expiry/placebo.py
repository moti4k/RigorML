"""Independent read from zipped CSV using integer time conversion and decimal prices."""

import csv
from datetime import datetime, timezone
from decimal import Decimal
from io import TextIOWrapper
import json
from pathlib import Path
import statistics
import sys
import zipfile

from ml_system.auto.seal import sha
from .fetch import EVENTS

HERE = Path(__file__).parent
H = 3600


def candles(path, kind, day):
    pin = dict(
        reversed(row.split())
        for row in (HERE / (kind + ".sha256")).read_text().splitlines()
    )
    if sha(path) != pin[path.name]:
        raise ValueError("Check file identity")
    divisor = 1000000 if kind == "spot" and int(day[:4]) >= 2025 else 1000
    data = {}
    with zipfile.ZipFile(path) as z, z.open(path.stem + ".csv") as stream:
        for row in csv.reader(TextIOWrapper(stream)):
            if row[0] == "open_time":
                continue
            t, fraction = divmod(int(row[0]), divisor)
            if t % H or fraction or t in data or (int(row[6]) // divisor != t + H - 1):
                raise ValueError("Invalid clock")
            if int(row[8]) > 0:
                data[t] = tuple(Decimal(row[i]) for i in [1, 4, 7])
    return data


def contrast(spot, perp, end):
    values = []
    for start in [end - 48 * H, end - 24 * H]:
        hours = range(start, start + 24 * H, H)
        x, y = [sum(leg[t][2] for t in hours) for leg in (spot, perp)]
        basis = [10000 * (perp[t][1] / spot[t][1] - 1) for t in hours]
        values.append(
            dict(
                spot_usdt=x,
                perp_usdt=y,
                share=x / (x + y),
                median_absolute_bp=statistics.median(map(abs, basis)),
                signed_close_bp=basis[-1],
            )
        )
    a, b = values
    return dict(
        earlier=a,
        last=b,
        change=b["share"] - a["share"],
        joint=b["share"] > a["share"] and b["spot_usdt"] > a["spot_usdt"],
    )


def run(root):
    primary = json.loads((HERE / "basis.json").read_bytes())
    out = {}
    for name, day in EVENTS.items():
        end = int(
            datetime.fromisoformat(day).replace(hour=9, tzinfo=timezone.utc).timestamp()
        )
        file = f"{name}USDT-1h-{day[:7]}.zip"
        a, b = [candles(root / k / file, k, day) for k in ("spot", "tape")]
        actual = contrast(a, b, end)
        saved = primary["events"][name]
        for period in ("earlier", "last"):
            for key, number in actual[period].items():
                if abs(float(number) - saved[period][key]) > 1e-6:
                    raise ValueError("Independent count differs")
        if (
            saved["joint"] != actual["joint"]
            or sum(t in a for t in range(end, end + 24 * H, H))
            != saved["active_spot_after"]
        ):
            raise ValueError("Different availability or joint result")
        prior = contrast(a, b, end - 48 * H)
        out[name] = dict(
            placebo_change=float(prior["change"]),
            placebo_joint=prior["joint"],
            primary_exceeds=actual["change"] > prior["change"],
        )
    return dict(events=out, plan=sha(HERE / "PLACEBO.md"))


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), sort_keys=True, indent=2))
