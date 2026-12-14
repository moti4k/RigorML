"""Execute with PYTHONPATH and working directory pointing at an unmodified v1.5.0 checkout."""
import json
from pathlib import Path
import sys
import time
from ml_system import lab
from ml_system.challenge import Run
from benchmarks.system.lab_panel import config


def main():
    folder = Path(sys.argv[1]).resolve()
    for entry in json.loads((folder/"manifest.json").read_text()):
        key = entry["name"]
        dest = folder/("legacy-"+key)
        if (dest/"comparison.json").exists():
            continue
        then = time.monotonic()
        try:
            if not (dest/"run.json").exists():
                cfg = config(entry, 160)
                cfg.update(exclude=[entry["source"]], timeout=300)
                lab.begin(dest, folder/entry["csv"], cfg, family=entry["source"], engine="codex",
                          purpose="production", mode="phases")
            report = lab.resume(dest)
            info = lab.predict(dest, folder/(key+"-query.csv"), folder/(key+"-legacy.csv"))
            run = Run(dest)
            choices = {k: run.attempt(k)["recipe"] for k in run.entries()}
            selected = report["selected"]
            trials = {k: run.result(k)["status"] for k in run.entries()}
            calls = [json.loads((dest/f"proposal-{k}.json").read_text()) for k in ("a", "b")]
            result = dict(choices=choices, selected=selected, seconds=time.monotonic()-then, fits=trials,
                          output=info["sha256"], calls=calls)
            with (dest/"comparison.json").open("x") as f:
                json.dump(result, f, allow_nan=False, indent=2)
            print(key, selected, flush=True)
        except Exception as exc:
            print(key, type(exc).__name__, str(exc)[:400], flush=True)


if __name__ == "__main__":
    main()
