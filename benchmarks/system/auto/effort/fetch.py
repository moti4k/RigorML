"""Download only the public datasets for the CPU benchmark and verify them before use."""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from .run import FILES, REG, SEOUL, sha, table

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    folder = cli.parse_args().raw
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in FILES:
        table(folder, name, fetch=True)
    extra = {key + ".tsv.gz": value for key, value in REG.items()}
    extra["seoul.zip"] = dict(sha256=SEOUL, source=(
        "https://archive.ics.uci.edu/static/public/560/seoul+bike+sharing+demand.zip"))
    for name, info in extra.items():
        path = folder / name
        if not path.exists():
            with urlopen(info["source"], timeout=90) as stream:
                raw = stream.read(8_000_000)
            if sha256(raw).hexdigest() != info["sha256"]:
                raise ValueError(f"Unverified download {name}")
            with path.open("xb") as f:
                f.write(raw)
        if sha(path) != info["sha256"]:
            raise ValueError(f"Changed input {name}")
