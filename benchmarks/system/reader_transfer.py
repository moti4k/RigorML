"""Descriptive matched development runs. Requires reviewed, already generated control scripts."""
import argparse
from pathlib import Path

from ml_system import lab
from ml_system.lab_agents import digest
from ml_system.fit_budget import sha
from ml_system.sealed import read, write
from .lab_panel import config

TASKS = ("hulls","effluent","requests")


def compare(data, entries, out, model):
    rows = {r["name"]:r for r in read(data/"manifest.json")}
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for i, key in enumerate(TASKS):
        row = rows[key]
        entry = entries/key/"entry.py"
        csv = data/row["csv"]
        if digest(entry.read_text()) != read(entry.parent/"receipt.json")["source"]:
            raise ValueError("Changed original model")
        if row.get("csv_sha256") and sha(csv) != row["csv_sha256"]:
            raise ValueError("Changed CSV")
        for full in (bool(i%2),not bool(i%2)):
            root = out/(key+("-all" if full else "-light"))
            if not (root/"run.json").exists():
                lab.begin(root,csv,config(row,42),family=row["family"], control=entry,
                          engine="codex",models={"b":model}, branches="b",full_reader=full)
            result = lab.resume(root)
            if result != lab.resume(root,"verify"):
                raise ValueError("Changed audit")
            proposal = read(root/"proposal-b.json")
            packet = read(root/"packets.json")["packets"]["b"]
            records.append(dict(name=key, full=full, csv=sha(csv), control=sha(entry),
                                recipe=proposal["recipe"], reference=proposal.get("reference"),
                                reader=packet.get("reader_audit",{}).get("audit"),
                                proposal=sha(root/"proposal-b.json"), report=result))
            print(key, full, proposal["recipe"], result["selected"],flush=True)
    write(out/"reader-transfer.json", records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data","entries","out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--model",required=True)
    args = cli.parse_args()
    compare(args.data,args.entries,args.out,args.model)
