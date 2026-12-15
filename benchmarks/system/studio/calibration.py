"""Check CPU pilot forecasts on three configurations. No performance threshold in CI."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics
import time

from examples.studio import batches
from ml_system.studio import pilot


CASES = ("digits", "binary", "regression")


def validate(rows):
    if list(rows) != list(CASES):
        raise ValueError("Missing or reordered cases")
    errors, covered, near = [], 0, 0
    for name in CASES:
        case = rows[name]
        r, refs = case["report"], case["alternatives"]
        if (
            r["state"] != "done"
            or r["steps"] != 24
            or r["probe_steps"] != 3
            or r["limit_gib"] != 1
            or [p["batch"] for p in r["probes"]] != list(batches.BATCHES)
            or set(refs) != {str(x) for x in batches.BATCHES}
        ):
            raise ValueError("Changed probes or comparisons")
        selected = pilot.choice(r["probes"], 90 - r["pilot_seconds"], 1.0, goal=r.get("goal", "speed"))
        if any(r[k] != selected[k] for k in ("batch", "ram_gib", "seconds")):
            raise ValueError("Decision disagrees with pilot")
        errors.append(abs(r["actual_seconds"] - r["seconds"]) / r["actual_seconds"])
        covered += int(r["actual_gib"] <= r["ram_gib"])
        best = min(a["seconds"] for a in refs.values())
        near += int(refs[str(r["batch"])]["seconds"] <= best * 1.30)
        if abs(refs[str(r["batch"])]["loss"] - case["validation"]) > 1e-8:
            raise ValueError("Selected model did not reproduce")
    return dict(covered=covered, within_30_percent=near, median_relative_error=statistics.median(errors))


def measure(quality=False):
    rows = {}
    for i, name in enumerate(CASES):
        case = batches.run(name, goal="minimize" if quality else "speed", fresh=quality)
        refs = {}
        # The selection and its predicted cost are already committed in memory.
        order = batches.BATCHES[i:] + batches.BATCHES[:i]
        prepare = batches.workload(name, fresh=quality)
        for size in order:
            value, elapsed, rss = pilot._train(prepare, size, 24, 0, time.monotonic() + 90, 1)
            refs[str(size)] = dict(seconds=elapsed, ram_gib=rss, loss=value)
        case["alternatives"] = refs
        rows[name] = case
    return dict(
        pilot_sha256=sha256(Path(pilot.__file__).read_bytes()).hexdigest(),
        example_sha256=sha256(Path(batches.__file__).read_bytes()).hexdigest(),
        cases=rows,
        check=validate(rows),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--quality", action="store_true", help="Run the later study on fresh splits")
    print(json.dumps(measure(cli.parse_args().quality), indent=2, allow_nan=False))
