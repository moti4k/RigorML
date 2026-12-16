"""Run the replication in a fresh CLI process using the unmodified study driver."""

import argparse
import json
from pathlib import Path
from . import study


def configure():
    # The published driver binds one panel per process. Preserve its exact source
    # hash, including the first panel's ten-task check. Never mix receipt sets.
    root = study.ROOT
    baseline = study.manifest()
    panel = json.loads((root / "repeat.json").read_bytes())["tasks"]
    hashes = dict(
        row.split() for row in (root / "replication.txt").read_text().splitlines()
    )
    if len(panel) != 5 or set(panel) & set(study.NAMES) or list(hashes) != panel:
        raise ValueError("Unexpected replication panel")

    def manifest():
        return baseline | {
            key: study.digest(root / key)
            for key in ("repeat.json", "replication.txt", "repeat.py")
        }

    study.NAMES = panel
    study.HASHES = hashes
    study.manifest = manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    opt = cli.add_mutually_exclusive_group(required=True)
    opt.add_argument("--download", action="store_true")
    opt.add_argument("--freeze", type=Path)
    opt.add_argument("--grade", type=Path)
    cli.add_argument("--expect")
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    configure()
    if a.download:
        study.download(a.folder)
    elif a.freeze:
        study.freeze(a.folder, a.freeze)
    elif a.expect and a.out:
        study.grade(a.folder, a.grade, a.expect, a.out)
    else:
        cli.error("--grade requires --expect and --out")
