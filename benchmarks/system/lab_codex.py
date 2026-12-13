"""Prepare standalone reference entries from schema only. Read and review every entry before fitting."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import ast
import json

import pandas as pd

from ml_system.challenge import seal
from ml_system.lab_agents import codex, digest
from ml_system.sealed import read

INSTRUCTION = """Solve this ML problem from scratch. Write an independent, strong sklearn 1.7.2 entry.
Return source as plain Python with def fit(x, y, *, metric, seed), returning a fitted estimator.
x is a pandas DataFrame with the displayed inputs only, y a numpy vector. For classification return
a model exposing sorted classes_ and predict_proba(x). Regression uses predict(x).
Must be joblib serializable. No lambda, external code, network, files or subprocesses.
Allowed imports numpy, pandas, scipy and sklearn. One CPU thread, small datasets below 3000 rows.
No hardcoded labels. Keep to one model or one pipeline and under 80 lines. Explain your choice briefly."""


def prepare(row, data, out, model, revision=None):
    columns = pd.read_csv(data / row["csv"], nrows=0).columns
    features = [c for c in columns if c not in (row["target"], row["group"], row["time"])]
    packet = {k: row[k] for k in ("brief", "metric", "task", "text", "group", "time")}
    packet["features"] = features
    if row.get("image_shape"):
        packet["image_shape"] = row["image_shape"]
    key = row["name"]
    dest = out / key
    dest.mkdir(parents=True, exist_ok=True)
    if revision:
        # The supervisor exports this file BEFORE confirmation. Only OOF evidence can enter a revision.
        record = read(revision / key / "feedback.json")
        if set(record) != {"source", "fold_scores", "error", "profile"}:
            raise ValueError("Unexpected revision input")
        packet["development_feedback"] = record
    if (dest / "receipt.json").exists():
        if read(dest / "receipt.json")["packet"] != digest(packet):
            raise ValueError("Packet changed")
        return
    instruction = INSTRUCTION
    if revision:
        instruction += " Improve your first attempt from its development feedback. Use a distinct strategy."
    answer, agent = codex(packet, instruction, ["source", "idea"], model=model, timeout=360)
    code = answer["source"].strip().removeprefix("```python").removesuffix("```").strip() + "\n"
    ast.parse(code)
    (dest / "entry.py").write_text(code)
    seal(dest / "receipt.json", dict(agent=agent, idea=answer["idea"], source=digest(code), packet=digest(packet)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--revision", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    def once(r):
        try:
            prepare(r, args.data, args.out, args.model, args.revision)
            print(r["name"], "ready", flush=True)
        except Exception as exc:
            print(r["name"], type(exc).__name__, str(exc)[:150], flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(once, read(args.data / "manifest.json")))


if __name__ == "__main__":
    main()
