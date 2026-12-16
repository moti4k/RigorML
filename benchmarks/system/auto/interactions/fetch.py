"""Fetch only the pinned public archives. Existing matching files may be reused."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen


def download(folder):
    for manifest in ("sources.json", "transfer.json"):
        for item in json.loads(
            Path(__file__).with_name(manifest).read_bytes()
        ).values():
            name = item["file"]
            if not (
                re.fullmatch(r"[a-z0-9_]+\.zip", name)
                and re.fullmatch(r"https://zenodo.org/records/[0-9]+", item["source"])
            ):
                raise ValueError("Invalid archive location")
            dest = folder / name
            if dest.exists():
                raw = dest.read_bytes()
            else:
                with urlopen(item["source"] + "/files/" + name, timeout=60) as stream:
                    raw = stream.read(2_000_000)
            if sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError(f"Archive differs from receipt for {name}")
            if not dest.exists():
                with dest.open("xb") as f:
                    f.write(raw)
            print(name, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    folder.mkdir(parents=True, exist_ok=True)
    download(folder)
