"""Optionally acquire the exact open research sample outside the checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

from .flow_replay import DATASET, REV


def fetch(folder, date, checksum):
    file = folder/f"pm{date}.parquet"
    if file.exists():
        if hashlib.sha256(file.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Existing partition differs for {date}")
        return
    year,month,day = date.split("-")
    url = (f"https://huggingface.co/datasets/{DATASET}/resolve/{REV}/trades/"
           f"year={year}/month={month}/day={day}/data.parquet")
    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as handle:
        temp = Path(handle.name)
    try:
        h = hashlib.sha256()
        with urlopen(url,timeout=60) as response,temp.open("wb") as stream:
            for _ in range(129):
                block = response.read(1024*1024)
                if not block:
                    break
                h.update(block)
                stream.write(block)
        if h.hexdigest() != checksum:
            raise ValueError(f"Partition changed or incomplete for {date}")
        os.link(temp,file)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--november",action="store_true",help="Fetch the third week only")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True,parents=True)
    root = Path(__file__).parent
    if args.november:
        panels = [json.loads((root/"flow-november-sources.json").read_bytes())]
    else:
        panels = json.loads((root/"flow-c113.json").read_bytes())["windows"].values()
    for panel in panels:
        for date,info in panel["days"].items():
            fetch(args.folder,date,info["sha256"])


if __name__ == "__main__":
    main()
