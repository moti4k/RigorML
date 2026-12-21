"""Inspect resources, run a local queue or follow your own training script."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

from importlib.util import find_spec

if __name__ == "__main__" and not find_spec("psutil"):
    import shlex

    requirements = Path(__file__).resolve().with_name("requirements.txt")
    args = [sys.executable, "-m", "pip", "install", "-r", str(requirements)]
    command = subprocess.list2cmdline(args) if sys.platform == "win32" else shlex.join(args)
    sys.exit("Install Studio in the linked environment with " + command)

from . import relay, route
from .probe import sample
from .runtime import (
    MODES,
    limits,
    arrange,
    ROOT,
    claim,
    dbdir,
    execute,
    register,
    request,
    settings,
    snapshot,
    update,
    worker,
)
from .server import serve


def main():
    parser = argparse.ArgumentParser(prog="python -m rigorml studio", description=__doc__)
    parser.add_argument(
        "--home",
        type=Path,
        default=Path(os.environ.get("RIGORML_QUEUE_HOME", Path.home() / ".rigorml" / "studio")),
        help="Private queue directory. Use the same one in every terminal",
    )
    subs = parser.add_subparsers(dest="action")
    relay.bind(subs)
    route.bind(subs)
    web = subs.add_parser("serve", help="Local dashboard. Read only unless --work is set")
    web.add_argument(
        "--plan",
        type=Path,
        help="Local tracker directory. Show check titles and the next test on this computer",
    )
    web.add_argument("--review", type=Path, help="Local snapshot from auto continue")
    web.add_argument("--review-receipt", help="SHA256 printed when saving the review")
    web.add_argument("--review-names", action="store_true", help="Show method IDs in the local browser")
    web.add_argument("--study", type=Path, help="Read an unattended directory without running it")
    web.add_argument("--study-card", type=Path, help="Opt in to display the matching card's goal and search budget")
    web.add_argument("--panel", type=Path, help="Separate local Arena nominations.json or batched agents.json")
    measure = subs.add_parser("measure", help="Profile a completed supervised recipe on its original held inputs")
    measure.add_argument("study", type=Path)
    measure.add_argument("data", type=Path)
    measure.add_argument("--expect", required=True, help="Frozen decision receipt")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument(
        "--peer", action="append", default=[], help="Existing trusted SSH destination for host telemetry"
    )
    web.add_argument(
        "--work", action="store_true", help="Also consume the local Arena queue and enable pause"
    )
    one = subs.add_parser("worker", help="Run local Arena jobs without the UI")
    one.add_argument("--once", action="store_true")
    config = subs.add_parser("config", help="Set persistent worker limits")
    config.add_argument("--mode", choices=[*MODES, "custom"])
    config.add_argument("--threads", type=int, help="Custom maximum total requested CPU threads")
    config.add_argument("--ram", type=float, help="Custom maximum total requested GiB")
    config.add_argument("--slots", type=int, default=1, help="Custom concurrent jobs, 1 to 4")
    config.add_argument(
        "--busy", type=float, default=85, help="Pause custom admissions above this CPU percentage"
    )
    config.add_argument("--reserve-gib", type=float, help="Disk headroom after scratch reservation")
    for action in ("pause", "resume", "status", "demo"):
        subs.add_parser(action)
    add = subs.add_parser("enqueue", help="Queue an experiment with a local dataset and card")
    add.add_argument("csv", type=Path)
    add.add_argument("card", type=Path)
    add.add_argument("--effort", choices=("fast", "card", "quality"), default="card")
    add.add_argument("--hold", action="store_true", help="Inspect or change the search depth before release")
    add.add_argument("--policy", choices=("adaptive", "strong", "random", "uniform"), default="adaptive")
    add.add_argument(
        "--auto", action="store_true", help="Run the full offline project with a verified report"
    )
    add.add_argument(
        "--defer",
        action="store_true",
        help="Hold this --auto project until local release or a trusted relay request",
    )
    add.add_argument("--library", action="store_true")
    add.add_argument("--memory", type=Path, help="Snapshot a local paired development ledger")
    add.add_argument("--experimental-transfer", action="store_true", help="Allow memory to reorder trials")
    run = subs.add_parser(
        "run", help="Run a trusted foreground script after admission. Put -- before the program"
    )
    action = subs.add_parser("queue", help="Reorder or hold a queued Arena run")
    action.add_argument("change", choices=["first", "hold", "release", "fast", "card", "quality"])
    action.add_argument("id")
    run.add_argument("--steps", type=int, help="Last planned training step")
    run.add_argument("--vram", type=float, default=0, help="GiB of NVIDIA VRAM. Zero hides CUDA")
    run.add_argument("--wait", type=int, default=300)
    run.add_argument("program", nargs=argparse.REMAINDER)
    for p in (add, run):
        p.add_argument("--hourly-usd", type=float, help="Optional per-job USD rate for active wall time")
        p.add_argument("--name", required=True)
        p.add_argument("--threads", type=int, default=1)
        p.add_argument("--ram", type=float, default=1, help="Estimated peak GiB")
        p.add_argument(
            "--scratch", type=float, default=0.1, help="Estimated temporary GiB on the queue volume"
        )
    a = parser.parse_args()
    if a.action == "route":
        return route.main(a)
    if a.action == "relay":
        return relay.main(a)
    if a.action == "measure":
        from .study import measure as profile
        print(json.dumps(profile(a.study, a.data, a.expect)))
        return
    history = None
    if getattr(a, "review", None):
        from .study import digest
        try:
            history = (a.review, digest(a.review_receipt), a.review_names)
        except ValueError:
            parser.error("--review requires --review-receipt with the saved SHA256")
    elif getattr(a, "review_receipt", None) or getattr(a, "review_names", False):
        parser.error("Supply --review and --review-receipt together")
    if getattr(a, "study_card", None) and not a.study:
        parser.error("--study-card requires --study")
    home = dbdir(a.home)
    from .session import connect
    connect(queue=home)
    if a.action is None or a.action == "serve":
        return serve(
            home,
            getattr(a, "port", 8765),
            getattr(a, "peer", []),
            getattr(a, "work", False),
            getattr(a, "plan", None),
            getattr(a, "study", None),
            getattr(a, "study_card", None),
            getattr(a, "panel", None),
            history,
        )
    if a.action == "worker":
        stop = threading.Event()
        try:
            return worker(home, stop, a.once)
        except KeyboardInterrupt:
            stop.set()
            return 130
    if a.action == "status":
        host = sample(home, first=True)
        print(json.dumps(dict(**snapshot(home, host), host=host), indent=2))
    elif a.action == "queue":
        arrange(home, a.id, a.change)
    elif a.action in ("config", "pause", "resume"):
        kwargs = {}
        if a.action == "config":
            if a.mode == "custom":
                kwargs["mode"] = limits(a.threads, a.ram, a.slots, a.busy)
            elif any(x is not None for x in (a.threads, a.ram)) or a.slots != 1 or a.busy != 85:
                parser.error("Use --mode custom with explicit scheduling limits")
            elif a.mode:
                kwargs["mode"] = a.mode
            if a.reserve_gib is not None:
                if not math.isfinite(a.reserve_gib) or a.reserve_gib < 0:
                    parser.error("Expected nonnegative disk reserve")
                kwargs["reserve"] = a.reserve_gib
        else:
            kwargs["paused"] = a.action == "pause"
        print(json.dumps(settings(home, **kwargs)))
    elif a.action == "demo":
        folder = home / ("input-" + uuid.uuid4().hex[:12])
        subprocess.run([sys.executable, str(ROOT / "examples/arena/make.py"), str(folder)], check=True)
        print(
            register(
                home,
                "Manufacturing · synthetic",
                request(ram=0.5, scratch=0.01),
                csv=folder / "train.csv",
                card=ROOT / "examples/arena/card.json",
            )
        )
    else:
        ask = request(a.threads, a.ram, a.scratch, getattr(a, "vram", 0))
        if a.action == "enqueue":
            key = register(
                home,
                a.name,
                ask,
                csv=a.csv,
                card=a.card,
                policy=a.policy,
                automatic=a.auto,
                hourly_usd=a.hourly_usd,
                library=a.library,
                memory=a.memory,
                transfer=a.experimental_transfer,
                defer=a.defer,
                hold=a.hold,
                effort=a.effort,
            )
            print(relay.ticket(home, key) if a.defer else key)
            return
        program = a.program[1:] if a.program[:1] == ["--"] else a.program
        if not program or a.wait < 0:
            parser.error("Provide a command after -- and a nonnegative wait")
        key = register(home, a.name, ask, steps=a.steps, hourly_usd=a.hourly_usd)
        print(key, flush=True)
        until = time.monotonic() + a.wait
        try:
            while not claim(home, sample(home, first=True), key):
                if time.monotonic() >= until:
                    update(home, key, status="expired", ended=time.time())
                    return 2
                time.sleep(2)
            return execute(home, key, program)
        except KeyboardInterrupt:
            update(home, key, status="interrupted", ended=time.time())
            return 130


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as err:
        sys.exit(str(err))
