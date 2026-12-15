"""Opt-in CPU and single-device CUDA batch probes inside a trusted foreground trainer.

A step is a fixed amount of work, for example one epoch, for every batch.
The callback must create fresh state. Checks are cooperative, between steps.
"""

import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time

import psutil

GIB = 1024**3


class BudgetExceeded(RuntimeError):
    """Stop at a safe boundary. The owner can save a checkpoint here."""


def positive(value, name):
    if type(value) not in (int, float) or not 0 < value <= 1e12 or not math.isfinite(value):
        raise ValueError(f"Invalid {name}")
    return value


def _policy(goal, tolerance):
    if (
        goal not in ("minimize", "maximize", "speed")
        or type(tolerance) not in (int, float)
        or not 0 <= tolerance <= 1e12
        or (goal == "speed" and tolerance)
    ):
        raise ValueError("Choose minimize, maximize or speed and an absolute validation tolerance")


def choice(probes, remaining, memory, *, goal, tolerance=0.0):
    """Stay on measured sizes. Break close timing ties in favor of a smaller peak."""
    _policy(goal, tolerance)
    viable = [p for p in probes if p["ram_gib"] <= memory and p["seconds"] * 1.2 <= remaining]
    if not viable:
        raise BudgetExceeded("No measured batch fits remaining time and memory with headroom")
    if goal != "speed":
        direction = 1 if goal == "minimize" else -1
        best = min(p["quality"] * direction for p in viable)
        viable = [p for p in viable if p["quality"] * direction <= best + tolerance]
    fastest = min(p["seconds"] for p in viable)
    return min(
        (p for p in viable if p["seconds"] <= fastest * 1.03), key=lambda p: (p["ram_gib"], p["batch"])
    )


def rss(children=True):
    me = psutil.Process()
    total = me.memory_info().rss
    for child in me.children(recursive=True) if children else ():
        try:
            total += child.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return total / GIB


class Watch:
    def __init__(self, deadline, memory):
        self.deadline, self.memory = deadline, memory
        self.stop = threading.Event()
        self.problem = None
        self.peak = 0.0
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.monitor, daemon=True)

    def sample(self, children=True):
        with self.lock:
            self.peak = max(self.peak, rss(children))

    def monitor(self):
        try:
            while not self.stop.wait(0.04):
                self.sample()
        except (psutil.Error, OSError) as exc:
            self.problem = exc

    def check(self, sample=False):
        if sample:
            self.sample()
        if self.problem:
            raise BudgetExceeded("Lost the RSS sample") from self.problem
        if time.monotonic() >= self.deadline:
            raise BudgetExceeded("Training deadline reached")
        if self.peak > self.memory:
            raise BudgetExceeded("Training RAM limit exceeded")

    def __enter__(self):
        self.check(sample=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        if exc[0] is None:
            self.check(sample=True)


def save(report):
    name = os.environ.get("RIGORML_PILOT")
    if name:
        target = Path(name)
        payload = json.dumps(report, allow_nan=False)
        with tempfile.NamedTemporaryFile("w", dir=target.parent, delete=False) as out:
            out.write(payload)
        tmp = Path(out.name)
        try:
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)


class CudaProbe:
    """Count PyTorch allocator reservations on the single device assigned by Studio."""

    def __init__(self):
        self.limit = positive(float(os.environ.get("RIGORML_VRAM_GIB", "0")), "Studio VRAM")
        import torch
        if torch.cuda.device_count() != 1:
            raise ValueError("A CUDA pilot needs exactly one visible GPU")
        self.device = torch.cuda

    def begin(self):
        self.device.synchronize()
        self.device.empty_cache()
        self.device.reset_peak_memory_stats()

    def check(self):
        self.device.synchronize()
        peak = self.device.max_memory_reserved() / GIB
        if peak > self.limit:
            raise BudgetExceeded("PyTorch reservations exceeded the VRAM request")
        return peak


def _train(factory, batch, steps, probes, deadline, memory, goal="speed", gpu=None):
    if gpu:
        gpu.begin()
    count = probes or steps
    start = time.monotonic()
    with Watch(deadline, memory) as watch:
        step = factory(batch, bool(probes))
        if gpu:
            gpu.check()
        watch.check(sample=True)
        for i in range(count):
            watch.check()
            answer = step(i + 1)
            if gpu:
                peak = gpu.check()
            watch.sample(children=False)
            watch.check()
            if i == 0:
                cold = time.monotonic()
        last = time.monotonic()
    elapsed = time.monotonic() - start
    if probes:
        # Count setup and first-step work only once. Use later steps for steady state.
        forecast = elapsed + (last - cold) * (steps - count) / (count - 1)
        item = dict(
            batch=batch,
            seconds=forecast,
            ram_gib=watch.peak * 1.2,
            observed_seconds=elapsed,
            observed_gib=watch.peak,
        )
        if gpu:
            if peak <= 0:
                raise ValueError("No CUDA allocations measured in the trainer")
            item.update(observed_vram_gib=peak, vram_gib=peak * 1.2)
        if goal != "speed":
            if isinstance(answer, (bool, str)) or not math.isfinite(float(answer)):
                raise ValueError("Return a finite development score at each probe")
            item["quality"] = float(answer)
        return item
    return answer, elapsed, watch.peak


def fit(factory, batches, *, steps, seconds, goal, tolerance=0.0, ram_gib=None, probe_steps=3, cuda=False):
    """Return (last_step_result, report). Use speed only for interchangeable batches.

    factory(batch_size, probing) returns step(one_based_index). Use a new model and
    a fresh random stream for every call. Include validation in representative
    steps, but avoid writes and other external effects during probes.
    """
    _policy(goal, tolerance)
    batches = list(batches)
    if (
        type(steps) is not int
        or type(probe_steps) is not int
        or not 2 <= probe_steps < steps
        or not 1 <= len(batches) <= 32
        or any(type(b) is not int or b <= 0 for b in batches)
        or len(set(batches)) != len(batches)
    ):
        raise ValueError(
            "Provide unique positive batches and at least two probe steps below the full count"
        )
    reservation = os.environ.get("RIGORML_RAM_GIB")
    if reservation is not None:
        cap = positive(float(reservation), "Studio RAM")
        ram_gib = cap if ram_gib is None else min(positive(ram_gib, "RAM"), cap)
    memory = positive(ram_gib, "RAM")
    gpu = CudaProbe() if cuda else None
    started = time.monotonic()
    deadline = started + positive(seconds, "seconds")
    report = dict(
        state="probing",
        probes=[],
        steps=steps,
        probe_steps=probe_steps,
        limit_gib=memory,
        goal=goal,
        tolerance=tolerance,
    )
    try:
        if gpu:
            report["vram_limit_gib"] = gpu.limit
        for batch in sorted(batches):
            item = _train(factory, batch, steps, probe_steps, deadline, memory, goal, gpu)
            report["probes"].append(item)
            save(report)
            if item["ram_gib"] > memory or (gpu and item["vram_gib"] > gpu.limit):
                # A higher batch may fit in an unusual trainer, but the next allocation has no margin.
                break
        selected = choice(
            [p for p in report["probes"] if not gpu or p["vram_gib"] <= gpu.limit],
            deadline - time.monotonic(), memory, goal=goal, tolerance=tolerance
        )
        report.update(
            state="training",
            batch=selected["batch"],
            seconds=selected["seconds"],
            ram_gib=selected["ram_gib"],
            pilot_seconds=time.monotonic() - started,
        )
        if gpu:
            report["vram_gib"] = selected["vram_gib"]
        save(report)
        result, elapsed, peak = _train(factory, selected["batch"], steps, 0, deadline, memory, gpu=gpu)
        if gpu:
            report["actual_vram_gib"] = gpu.check()
        report.update(state="done", actual_seconds=elapsed, actual_gib=peak)
        save(report)
        return result, report
    except BaseException as exc:
        report["state"] = "limit" if isinstance(exc, BudgetExceeded) else "failed"
        save(report)
        raise


def public(path):
    """Read only the small numeric summary. Discard unknown fields, paths and free text."""
    try:
        if path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as stream:
            content = stream.read(16385)
        if len(content) > 16384:
            return None
        raw = json.loads(content)
        state = raw["state"]
        if state not in ("training", "done") or type(raw.get("batch")) is not int:
            return None
        keys = ["batch", "seconds", "ram_gib", "pilot_seconds"]
        if state == "done":
            keys.extend(("actual_seconds", "actual_gib"))
        if "vram_gib" in raw:
            keys.extend(("vram_gib", "vram_limit_gib"))
            if state == "done":
                keys.append("actual_vram_gib")
        return {k: positive(raw[k], k) for k in keys}
    except (TypeError, KeyError, ValueError, OSError, RecursionError):
        return None
