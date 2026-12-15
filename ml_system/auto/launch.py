"""Execute a pinned local CPU wave. Hold final labels until a separate verify command."""

from datetime import datetime, timezone
import json
from math import ceil
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import seal
from .allocate import _stamp


def check(wave, host, now):
    if wave.get("status") != "ready" or not wave["queue"]:
        raise ValueError("No ready wave")
    job = wave["queue"][0]
    if job["host"] != host or "runner" not in job or job["gpus"]:
        raise ValueError("First item needs a matching CPU host and a pinned runner")
    if _stamp(wave["as_of"]) > now:
        raise ValueError("Check host clocks")
    if wave["stop_search_at"] and (
        _stamp(wave["stop_search_at"]) - now
    ).total_seconds() < job.get("path_seconds", job["seconds"]):
        raise ValueError("No longer fits before delivery. Replan this wave.")
    return job


def launch(a):
    if os.name != "posix":
        raise ValueError("Local launch needs POSIX process groups")
    wave = seal.load(a.wave, a.expect)
    job = check(wave, a.host, datetime.now(timezone.utc))
    spec = job["runner"]
    card = seal.load(a.card, spec["card_sha256"])
    ctx = wave["context"]
    if (
        card["family"] != ctx["family"]
        or card["domain"] != ctx["domain"]
        or card["contract"]["metric"] != ctx["metric"]
        or not 0 < card["seconds"] <= job["seconds"]
        or seal.sha(a.data) != spec["data_sha256"]
    ):
        raise ValueError("Wrong task, time cap or input digest")
    if a.root.exists():
        raise ValueError("Use a new job directory")
    command = [
        sys.executable,
        "-m",
        "rigorml",
        "auto",
        "run",
        str(a.root / "run"),
        str(a.data.resolve()),
        str(a.card.resolve()),
        "--effort",
        spec["effort"],
        "--fit-workers",
        str(spec["workers"]),
        "--stop-after-freeze",
        "--skip-review",
    ]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    check(wave, a.host, datetime.now(timezone.utc))
    # Prevent accidental re-use within this local queue, including renamed copies.
    marker = a.wave.parent / (".launch-" + a.expect)
    try:
        seal.save(marker, dict(job=job["id"], wave=a.expect))
    except FileExistsError:
        raise ValueError(
            "Wave already launched in this directory. Check its result before replanning."
        ) from None
    a.root.mkdir(parents=True, mode=0o700)
    started = time.monotonic()
    status, receipt = "failed", None
    proc = None
    try:
        with (a.root / "output.log").open("xb") as log:
            proc = subprocess.Popen(
                command,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            rc = proc.wait(
                timeout=max(0.0, job["seconds"] - (time.monotonic() - started))
            )
        if rc:
            raise ValueError("Fit failed. Inspect output.log")
        choice = a.root / "run/choice.json"
        receipt = seal.sha(choice)
        selected = seal.load(choice, receipt)
        if selected["data"] != spec["data_sha256"] or selected["card"] != card:
            raise ValueError("Inputs changed during dispatch")
        status = "completed"
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        status = "stopped"
        raise TimeoutError(
            "Stopped the fit process group. Charge result.json before replanning."
        ) from None
    finally:
        cost = max(1, ceil(time.monotonic() - started))
        record = dict(id=job["id"], wave=a.expect, seconds=cost, status=status)
        seal.save(a.root / "result.json", record)
    return dict(result=record, receipt=receipt, stage="frozen")


def bind(cmds):
    p = cmds.add_parser("launch", help=__doc__)
    for key in ("root", "wave", "data", "card"):
        p.add_argument(key, type=Path)
    p.add_argument("--expect", required=True)
    p.add_argument("--host", required=True)


def main(a):
    print(json.dumps(launch(a), indent=2))
