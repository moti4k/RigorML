"""Follow-up, conditional likelihood and causal intercept correction."""

from argparse import ArgumentParser
from datetime import date
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from ml_system.auto import arrival, intensity_review, seal
from .prepare import ASSETS, MONTHS, VENUES, HERE, h, filename, sources


def evaluate(folder):
    files = sources()
    for doc in ("extra", "xrp"):
        files.update(
            {
                name: digest
                for digest, name in [
                    line.split()
                    for line in (HERE / (doc + ".sha256")).read_text().splitlines()
                ]
            }
        )
    frozen = json.loads((HERE / "clocks.json").read_bytes())["panels"]
    panels = {}
    for asset in (*ASSETS, "SOLUSDT", "XRPUSDT"):
        days = []
        months = MONTHS[2:] if asset in frozen else MONTHS
        for m in months:
            pair = []
            start = (date(2026, m, 1) - date(1970, 1, 1)).days * 86400 * 1_000_000
            for venue in VENUES:
                name = filename(m, asset, venue, "trades")
                if seal.sha(folder / name) != files[name]:
                    raise ValueError("Changed trade file")
                pair.append(arrival.load(folder / name, start)["arrival"])
            days.append(pair)
        panels[asset] = {}
        for i, k in enumerate(VENUES):
            if asset in frozen:
                w = frozen[asset][k]["arrival"]["weights"]
            else:
                w = arrival.train([(pair[i], pair[1 - i]) for pair in days[:2]])
            rows = []
            for j, pair in enumerate(days[-2:]):
                y = pair[i]
                local = h.kernels(y)
                cross = np.column_stack((local, h.kernels(pair[1 - i])))
                keep = arrival.BURN
                r = intensity_review.decompose(
                    y[keep],
                    h.predict(w["local"], local[keep]),
                    h.predict(w["cross"], cross[keep]),
                    np.arange(h.DAY)[keep] // 36000,
                )
                if asset in frozen and not np.isclose(
                    r["full"],
                    frozen[asset][k]["arrival"]["tests"][j]["difference"],
                    atol=1e-9,
                ):
                    raise ValueError("Different activity contrast")
                rows.append(r)
            panels[asset][k] = dict(weights=w, tests=rows)
    return dict(
        panels=panels,
        code={
            Path(p).name: seal.sha(p)
            for p in (
                arrival.__file__,
                intensity_review.__file__,
                __file__,
                h.__file__,
                HERE / "clocks.json",
                HERE / "RATES.md",
                HERE / "xrp.sha256",
            )
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(seal.save(args.output, evaluate(args.folder)))
