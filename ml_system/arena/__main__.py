"""RigorML Lab Arena. Compare strong starters and paired changes on separate development units."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .budget import flags
from .bundle import replay
from .decision import POLICIES
from .workflow import audit, freeze, remember


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="python -m rigorml lab arena")
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("run", "grade", "verify", "predict", "remember"):
        command = actions.add_parser(name)
        command.add_argument("root", type=Path)
        command.add_argument("csv", type=Path, help="Original labeled input")
        if name == "run":
            command.add_argument("card", type=Path)
            flags(command)
            command.add_argument("--policy", choices=POLICIES, default="adaptive")
            command.add_argument("--gate", choices=("guarded", "stable", "open"), default="guarded")
            command.add_argument("--memory", type=Path)
            command.add_argument("--experimental-transfer", action="store_true",
                                 help="Use memory to reorder adaptive or uniform trials. Default is read-only")
            command.add_argument("--library", action="store_true", help="Attach family-filtered research to the researcher")
            command.add_argument("--model", help="Optional Codex model, only for direct or panel")
            command.add_argument("--stop", choices=("freeze", "audit"), default="audit")
        else:
            command.add_argument("--expect", required=True, help="Original SHA256 of decision.json")
        if name == "predict":
            command.add_argument("inputs", type=Path)
            command.add_argument("out", type=Path)
            command.add_argument("--backup", action="store_true")
        if name == "remember":
            command.add_argument("ledger", type=Path)
    a = parser.parse_args()
    if a.action == "run":
        receipt = freeze(a.root, a.csv, json.loads(a.card.read_text()), policy=a.policy,
                         effort=a.effort, fit_workers=a.fit_workers, gate=a.gate, memory=a.memory, library=a.library, model=a.model, transfer=a.experimental_transfer)
        answer = dict(receipt=receipt)
        if a.stop == "audit":
            answer = audit(a.root, a.csv, receipt)
    elif a.action == "grade":
        answer = audit(a.root, a.csv, a.expect)
    elif a.action == "verify":
        _, d, outputs = replay(a.root, a.csv, a.expect)
        answer = dict(receipt=a.expect, reproduced=list(outputs), rows=len(d.audit))
    elif a.action == "predict":
        frame = replay(a.root, a.csv, a.expect, pd.read_csv(a.inputs), a.backup)
        frame.to_csv(a.out, mode="x", index=False)
        answer = dict(receipt=a.expect, rows=len(frame), backup=a.backup)
    else:
        answer = remember(a.root, a.csv, a.expect, a.ledger)
    print(json.dumps(answer, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
