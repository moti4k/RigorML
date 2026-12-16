"""Reacquire the public first-day archives, never sign in or read account tokens."""

from argparse import ArgumentParser
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen
from ml_system.auto import seal
from . import prepare


def inventory():
    hashes = prepare.sources()
    for doc in ("extra", "xrp"):
        hashes.update(
            {
                f: d
                for d, f in [
                    line.split()
                    for line in (prepare.HERE / (doc + ".sha256"))
                    .read_text()
                    .splitlines()
                ]
            }
        )
    links = {}
    for month in prepare.MONTHS:
        for venue in prepare.VENUES:
            for a in (*prepare.ASSETS, "SOLUSDT", "XRPUSDT"):
                for k in ("quotes", "trades") if a in prepare.ASSETS else ("trades",):
                    name = prepare.filename(month, a, venue, k)
                    links[name] = (
                        f"https://datasets.tardis.dev/v1/{venue}/{k}/2026/{month:02d}/01/{a}.csv.gz"
                    )
    if links.keys() != hashes.keys():
        raise ValueError("Check file list")
    return {f: (url, hashes[f]) for f, url in links.items()}


def fetch(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, (url, digest) in inventory().items():
        dest = root / name
        if not dest.exists():
            # Write into this directory so publishing cannot cross filesystems.
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
                temp = Path(out.name)
            try:
                with urlopen(url, timeout=120) as feed, temp.open("wb") as stream:
                    while chunk := feed.read(512 * 1024):
                        stream.write(chunk)
                        if stream.tell() > 320_000_000:
                            raise ValueError("Larger than the pinned archive")
                if seal.sha(temp) != digest:
                    raise ValueError(f"Different upstream archive {name}")
                os.link(temp, dest)
            finally:
                temp.unlink(missing_ok=True)
        if seal.sha(dest) != digest:
            raise ValueError(f"Different existing file {name}")
        print(name, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    fetch(cli.parse_args().raw)
