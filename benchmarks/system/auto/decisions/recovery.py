"""POSIX process loss under a synthetic calendar. No live jobs, GPU or remote access."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

from ml_system.auto import stages

DAY = 86400
EPOCH = 1800000000
DESIGN = {"experiment": "clock and failure drill", "version": 1}


class Clock:
    def __init__(self, value=EPOCH):
        self.now = value

    def time(self):
        return self.now


def _lost(root, pin):
    clock = Clock(EPOCH + DAY)
    with patch.object(stages, "time", clock), stages.writer(
        root, pin, design=DESIGN
    ) as run:

        def vanish():
            os._exit(47)

        run.step("retry", vanish)


def simulate(days):
    if os.name != "posix" or days not in (7, 30):
        raise ValueError(
            "This drill uses POSIX locks and a seven or thirty day calendar"
        )
    clock = Clock()
    counts = {}

    def record(name, seconds, *, failure=None):
        def work():
            counts[name] = counts.get(name, 0) + 1
            clock.now += seconds
            if failure:
                raise failure
            return name, name.encode()

        return work

    with tempfile.TemporaryDirectory() as tmp, patch.object(stages, "time", clock):
        root = Path(tmp) / "first"
        pin = stages.initialize(root, design=DESIGN, seconds=days * DAY, reserve=7200)
        with stages.writer(root, pin, design=DESIGN) as run:
            run.step("baseline", record("baseline", 120))
            prefix = run.head
        child = subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.system.auto.decisions.recovery",
                "--lost",
                str(root),
                pin,
            ],
            timeout=30,
        )
        if child.returncode != 47:
            raise RuntimeError("The simulated worker did not reach its checkpoint")
        clock.now = EPOCH + DAY + 600
        pending = stages.Run(root, pin, prefix=prefix).report()
        if pending["pending_seconds"] != 600:
            raise ValueError("Pending downtime differs")
        transferred = Path(tmp) / "second"
        shutil.copytree(root, transferred)
        with stages.writer(transferred, pin, design=DESIGN, prefix=prefix) as run:
            run.step("baseline", record("baseline", 120))
            run.step("retry", record("retry", 60))
            try:
                run.step("large", record("large", 30, failure=MemoryError()))
            except MemoryError:
                pass
            run.step("smaller", record("smaller", 30))
            for day in range(2, days):
                clock.now = EPOCH + day * DAY
                run.step(f"day-{day}", record(f"day-{day}", 45))
            clock.now = run.job["until"] - 7210
            try:
                run.step("underestimated", record("underestimated", 20), estimate=5)
            except TimeoutError:
                pass
            try:
                run.step("beyond-search", record("beyond-search", 1))
            except TimeoutError:
                pass
            run.step("deliver", record("deliver", 60), phase="delivery")
            run.step("verify", record("verify", 30), phase="audit")
            result = run.report()

        clock.now += DAY * 10
        reloaded = stages.Run(transferred, pin, prefix=prefix).report()
        if (
            result != reloaded
            or result["phase"] != "closed"
            or counts["baseline"] != 1
            or "beyond-search" in counts
            or result["deadline"] != EPOCH + days * DAY
            or result["search_overrun_seconds"] != 10
            or result["attempt_seconds"]["interrupted"] != 600
            or result["failures"] != {"MemoryError": 1, "TimeoutError": 1}
            or result["remaining"] != 7100
            or result["elapsed"]
            != sum(result["attempt_seconds"].values())
            + result["outside_attempts_seconds"]
        ):
            raise ValueError("Recovery, clock or charging invariant failed")
        return dict(
            simulated_days=days,
            actual_child_exit=child.returncode,
            baseline_invocations=counts["baseline"],
            result=result,
        )


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--lost":
        _lost(Path(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) == 1:
        print(json.dumps([simulate(n) for n in (7, 30)], indent=2))
    else:
        raise SystemExit("Run without arguments")
