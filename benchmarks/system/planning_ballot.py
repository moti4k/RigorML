"""Score fixed multiple-choice classification prompts using a local Codex installation."""
import argparse
import gzip
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

from .planning_c86 import CASES, MENU, check, digest


def ballot(prompt, model):
    # The model is a benchmark subject. Only ten two-letter classifications are accepted.
    letters = [a + b for a in MENU for b in MENU if a != b]
    fields = {f"T{i+1:02d}": {"type": "string", "enum": letters} for i in range(len(CASES))}
    spec = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    with TemporaryDirectory() as d:
        path = Path(d)
        (path / "choices.json").write_text(json.dumps(spec))
        cmd = ["codex", "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
               "-s", "read-only", "-m", model, "-c", 'web_search="disabled"',
               "-c", 'model_reasoning_effort="low"', "--output-schema", str(path / "choices.json"),
               "--json", "-o", str(path / "votes.json"), "-"]
        run = subprocess.run(cmd, input=prompt, text=True, capture_output=True, cwd=d, timeout=240)
        events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
        if run.returncode:
            raise RuntimeError([e.get("message", "")[:240] for e in events if e["type"] == "error"]
                               or f"CLI exit {run.returncode}")
        if any(e.get("item", {}).get("type") not in (None, "agent_message", "reasoning") for e in events):
            raise ValueError("This benchmark disallows actions during prediction")
        result = json.loads((path / "votes.json").read_bytes())
        usage = next((e.get("usage") for e in events if e["type"] == "turn.completed"), None)
        return dict(votes=result, hash=digest(prompt), model=model, usage=usage)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--model", required=True)
    args = cli.parse_args()
    packages = json.loads(gzip.decompress((args.base / "prompts.json.gz").read_bytes()))
    dest = args.base / "votes.json"
    records = json.loads(dest.read_bytes()) if dest.exists() else {}
    order = sorted(packages["prompts"])
    random.Random(86).shuffle(order)
    for name in order:
        if name in records:
            if records[name]["model"] != args.model:
                raise ValueError("All arms must use the same model")
            continue
        records[name] = ballot(packages["prompts"][name], args.model)
        tmp = dest.with_suffix(".part")
        tmp.write_text(json.dumps(records, indent=2) + "\n")
        tmp.replace(dest)
        print(name, "recorded", flush=True)
    check(packages, records)
