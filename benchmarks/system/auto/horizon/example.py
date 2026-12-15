"""Build a dry-run forecast and a separate follow-up using only the archived TRAIN split."""

import argparse
import json
from pathlib import Path
from . import policy
from ml_system.auto import seal


def inputs():
    pins = json.loads((policy.HERE / "receipts.json").read_bytes())
    curves = seal.load(policy.HERE / "curves.json", pins["curves"])
    c = curves["cases"][0]
    pilot = policy.pilot(c, c["curves"])
    row = {k: v for k, v in pilot.items() if k not in ("scope", "seconds", "exclude")}
    row["scores"] = {
        k: [blocks[str(n)]["loss"] for n in policy.STEPS]
        for k, blocks in c["curves"].items()
    }
    return pilot, policy.history(), dict(scope=policy.SCOPE, race=row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    folder = cli.parse_args().folder
    folder.mkdir(exist_ok=True, parents=True)
    pilot, archive, observed = inputs()
    seal.save(folder / "pilot.json", pilot)
    seal.save(folder / "observed.json", observed)
    print(seal.save(folder / "history.json", archive))
