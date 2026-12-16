"""Public archive downloader. Fetch held files only after all choices have been recorded."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from ml_system.auto.seal import load, sha

ROOT = Path(__file__).parent
PANEL = json.loads((ROOT / "panel.json").read_bytes())
BASE = "https://tabrepo.s3.us-west-2.amazonaws.com/contexts/2023_11_14"


def files(side):
    for case in PANEL:
        tid = case["task"]
        if side == "val":
            url = f"https://openml.org/api_splits/get/{tid}/Task_{tid}_splits.arff"
            yield f"{tid}.arff", url, case["split"]
        for fold, digest in enumerate(case["metadata"]):
            url = f"{BASE}/model_predictions/{case['name']}/{fold}"
            directory = f"{tid}/{fold}"
            if side == "val":
                yield f"{directory}/metadata.json", f"{url}/metadata.json", digest
            for name in (f"label-{side}.csv.zip", f"pred-{side}.dat"):
                yield f"{directory}/{name}", f"{url}/{name}", None
    if side == "test":
        yield "configs.parquet", f"{BASE}/configs.parquet", None


def download(root, item):
    relative, url, expected = item
    path = root / relative
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--max-filesize",
                "50000000",
                "--max-time",
                "120",
                "--retry",
                "3",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
        if expected and sha(tmp) != expected:
            raise ValueError(f"Changed upstream file: {relative}")
        tmp.replace(path)
    if expected and sha(path) != expected:
        raise ValueError(f"Wrong checksum: {relative}")
    return path.stat().st_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=["val", "test"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--expect")
    args = parser.parse_args()
    if args.side == "test":
        from .run import verify

        verify(load(args.root / "choices.json", args.expect))
    start = time.monotonic()
    size = 0
    with ThreadPoolExecutor(4) as pool:
        for i, count in enumerate(
            pool.map(lambda item: download(args.root, item), files(args.side)), 1
        ):
            size += count
            if i % 20 == 0:
                print(i, size, flush=True)
    print(json.dumps(dict(seconds=time.monotonic() - start, bytes=size, files=i)))


if __name__ == "__main__":
    main()
