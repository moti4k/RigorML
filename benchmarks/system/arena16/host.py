"""Run a bounded hosted proposal comparison using only public discovery summaries."""
import argparse
import json
from pathlib import Path

from ml_system.arena.agents import council
from ml_system.idea_memory import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packets", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model")
    args = parser.parse_args()
    packets = json.loads(args.packets.read_text())
    data = dict(choices={}, costs=[])
    for start in range(0, len(packets), 6):
        keys = list(packets)[start:start+6]
        inputs = [packets[k] for k in keys]
        for direct in (True, False):
            print(start, "direct" if direct else "panel", flush=True)
            answers, receipts = council(inputs, direct=direct, model=args.model, trace=args.out.with_suffix(".sessions"))
            data["costs"].append(dict(tasks=keys, receipts=receipts))
            for k, choice in zip(keys, answers, strict=True):
                data["choices"].setdefault(k, dict(packet=fingerprint(packets[k]))).update(choice)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
