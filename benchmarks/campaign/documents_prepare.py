"""Verify the two source archives and prepare the pinned numerical pixel regression task."""
import argparse
from pathlib import Path
import re
from zipfile import ZipFile

from ml_system.campaign.mle_replay import official, verify
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.temporal_run import files_at, pin

HERE = Path(__file__).resolve().parent
TASK = HERE/"tasks/mle-documents-c82.json"


def prepare(root, reference):
    plan = read(TASK)
    base = root/"data"
    raw, public, private = (base/k for k in ("raw", "public", "private"))
    module = official(reference, plan, "prepare")
    for name, checksum in plan["archives"].items():
        if sha(raw/name) != checksum:
            raise ValueError(f"Different archive {name}")
        with ZipFile(raw/name) as archive:
            items = [f for f in archive.infolist() if not f.is_dir()]
            folder = Path(name).stem
            if (len(items) != 144 or len({f.filename for f in items}) != 144
                    or any(not re.fullmatch(rf"{folder}/[0-9]+\.png", f.filename) or f.file_size > 1_000_000
                           for f in items)
                    or any(f.filename != folder+"/" and f not in items for f in archive.infolist())):
                raise ValueError("Unexpected archive members")
    if not (root/"prepared.json").exists():
        for path in (public, private):
            path.mkdir()
        module.prepare(raw, public, private)
    for k in ("private", "public"):
        verify(base/k, plan["prepared_md5"][k])
    if len(list((public/"train").glob("*.png"))) != 115 or len(list((public/"test").glob("*.png"))) != 29:
        raise ValueError("Unexpected task size")
    pin(root/"prepared.json", dict(task=sha(TASK), preparer=sha(Path(module.__file__)), files=files_at(base)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.reference)
