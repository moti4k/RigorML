"""Paired venue-clock scenarios, six exploration files followed by six untouched files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from ml_system import crossing
from .btc_data import PARTS
from .repair_first import write_once


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    sources = json.loads((root / "sources.json").read_text())
    if [r["part"] for r in sources] != list(PARTS):
        raise ValueError("Unexpected partitions")
    code = sha256(Path(crossing.__file__).read_bytes()).hexdigest()
    for phase, files in [("early", sources[:6]), ("later", sources[6:])]:
        by_file = {}
        for file in files:
            part = file["part"]
            if sha256((root / (part+".parquet")).read_bytes()).hexdigest() != file["sha256"]:
                raise ValueError("Source changed")
            path = root / ("quotes-" + part + ".parquet")
            quotes = pd.read_parquet(path)
            if len(quotes) != file["rows"]:
                raise ValueError("Quote count changed")
            by_file[part] = {str(d): dict(crossing.opportunities(quotes, delay=d)) for d in (0, 250, 750)}
            file["quotes_sha256"] = sha256(path.read_bytes()).hexdigest()
        pooled = {d:{rule:crossing.summarize([r[d][rule] for r in by_file.values()])
                     for rule in crossing.RULES} for d in ("0", "250", "750")}
        if phase == "early":
            # Choose only between active rules for this diagnostic. Zero net is the abstention hurdle.
            scores = {k:r["net_per_trip"]["0.5"] for k, r in pooled["250"].items()
                      if r["measured"] >= 1000}
            best = max(scores, key=scores.get)
            decision = best if scores[best] > 0 else "flat"
        write_once(out / (phase+".json"), dict(sources=files, code=code, pooled=pooled, by_file=by_file,
                                               best_active_early=best, decision=decision))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
