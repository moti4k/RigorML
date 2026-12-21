"""Durable checkpoints for a trusted Python experiment on a local POSIX filesystem."""

from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile
import time

from .seal import encode, sha


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def persist(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        name = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    try:
        # Never replace an earlier event.
        os.link(name, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        name.unlink(missing_ok=True)


def initialize(root, *, design, seconds, reserve):
    if (
        not design
        or type(seconds) is not int
        or type(reserve) is not int
        or not 0 < reserve < seconds
    ):
        raise ValueError(
            "Specify a design, total seconds and a positive delivery reserve"
        )
    start = time.time()
    job = dict(
        schema=1, design=design, start=start, until=start + seconds, reserve=reserve
    )
    payload = encode(job)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    persist(root / "job.json", payload)
    return digest(job)


class Run:
    def __init__(self, root, expected, *, prefix=None, verify=True):
        self.root = root
        self.job = json.loads((root / "job.json").read_bytes())
        self.head = digest(self.job)
        if self.head != expected or not expected:
            raise ValueError("Changed job or wrong initial receipt")
        self.receipts = [self.head]
        self.events = []
        self.completed = {}
        self.pending = None
        self.audit_id = None
        self.phase = "search"
        self.last = self.job["start"]
        self.writable = False
        seen = prefix in (None, self.head)
        for path in sorted(root.glob("event-*.json")):
            if path != self.path():
                raise ValueError("Missing or repeated event")
            self._apply(json.loads(path.read_bytes()))
            seen |= prefix == self.head
        if not seen:
            raise ValueError("Expected earlier receipt missing")
        if verify:
            for event in self.completed.values():
                if event["artifact"]:
                    self.artifact(event["id"])

    def path(self):
        return self.root / f"event-{len(self.events)+1:08d}.json"

    def _apply(self, e):
        if e["previous"] != self.head or digest(e["data"]) != e["digest"]:
            raise ValueError("Changed event chain")
        r = e["data"]
        if (
            not math.isfinite(r["time"])
            or r["time"] < self.last
            or self.phase == "closed"
        ):
            raise ValueError("Clock rollback or closed study")
        if r["type"] == "start":
            if (
                self.pending
                or r["id"] in self.completed
                or r["phase"] not in {"search", "delivery", "audit"}
            ):
                raise ValueError("Invalid trial transition")
            if (
                self.phase == "audit"
                and r["phase"] != "audit"
                or self.phase != "search"
                and r["phase"] == "search"
            ):
                raise ValueError("Cannot reopen an earlier phase")
            cutoff = self.job["until"] - (self.job["reserve"] if r["phase"] == "search" else 0)
            if r["until"] != cutoff or r["time"] > cutoff:
                raise ValueError("Attempt outside the registered deadline")
            if r["phase"] == "audit":
                if not any(
                    row["phase"] == "delivery" for row in self.completed.values()
                ):
                    raise ValueError("Freeze delivery before audit")
                if self.audit_id and r["id"] != self.audit_id:
                    raise ValueError("Cannot substitute an audit on recovery")
                self.audit_id = r["id"]
            self.phase = r["phase"]
            self.pending = r
        elif r["type"] in {"done", "interrupted", "failed"}:
            if not self.pending or r["id"] != self.pending["id"]:
                raise ValueError("Unmatched attempt")
            if r["type"] == "done":
                if r["phase"] != self.phase:
                    raise ValueError("Changed attempt phase")
                if r["time"] > self.pending["until"]:
                    raise ValueError("Attempt finished over budget")
                self.completed[r["id"]] = r
                if self.phase == "audit":
                    self.phase = "closed"
            self.pending = None
        else:
            raise ValueError("Unknown event")
        self.last = r["time"]
        self.head = digest(e)
        self.receipts.append(self.head)
        self.events.append(r)

    def _append(self, kind, name, **extra):
        if not self.writable:
            raise ValueError("Use the writer context")
        data = dict(type=kind, id=name, time=time.time(), **extra)
        event = dict(previous=self.head, data=data, digest=digest(data))
        path = self.path()
        self._apply(event)
        try:
            persist(path, encode(event))
        except BaseException:
            self.writable = False
            raise

    def remaining(self, phase="search"):
        now = time.time()
        if now < self.last:
            raise ValueError("Clock rollback")
        return max(
            0,
            self.job["until"] - now - (self.job["reserve"] if phase == "search" else 0),
        )

    def artifact(self, name):
        entry = self.completed[name]
        expected = entry["artifact"]
        if (
            not expected
            or len(expected) != 64
            or not all(c in "0123456789abcdef" for c in expected)
        ):
            raise ValueError("Missing artifact digest")
        path = self.root / expected
        if path.is_symlink() or sha(path) != expected:
            raise ValueError("Changed checkpoint")
        return path

    def step(self, name, fn, *, phase="search", estimate=0):
        """Cache one (JSON value, optional bytes) result by immutable step ID."""
        if not self.writable or not isinstance(name, str) or not name.strip():
            raise ValueError("Supply a step ID in the writer context")
        if name in self.completed:
            r = self.completed[name]
            if r["phase"] != phase:
                raise ValueError("Step reused in a different phase")
            if r["artifact"]:
                self.artifact(name)
            return json.loads(encode(r["value"]))
        if (
            not math.isfinite(estimate)
            or estimate < 0
            or self.remaining(phase) <= estimate
        ):
            raise TimeoutError("Insufficient time for this step")
        until = self.job["until"] - (self.job["reserve"] if phase == "search" else 0)
        self._append("start", name, phase=phase, until=until)
        try:
            value, blob = fn()
            value = json.loads(encode(value))
            pin = None
            if blob is not None:
                if not isinstance(blob, bytes) or not blob:
                    raise ValueError("Checkpoint must contain bytes")
                pin = sha256(blob).hexdigest()
                path = self.root / pin
                if path.exists():
                    if path.is_symlink() or sha(path) != pin:
                        raise ValueError("Changed existing artifact")
                else:
                    persist(path, blob)
            if time.time() > until:
                raise TimeoutError("Late result. Keep the last complete checkpoint.")
        except BaseException as exc:
            self._append("failed", name, reason=type(exc).__name__)
            raise
        self._append("done", name, phase=phase, value=value, artifact=pin)
        return json.loads(encode(value))

    def report(self):
        # Use a single wall clock and freeze the entire report on close. A
        # pending attempt is not included in any completed attempt category.
        now = self.last if self.phase == "closed" else time.time()
        if now < self.last:
            raise ValueError("Clock rollback")
        cutoff = self.job["until"] - self.job["reserve"]
        durations = {"done": 0.0, "interrupted": 0.0, "failed": 0.0}
        failures = {}
        late = 0.0
        for a, b in zip(self.events[::2], self.events[1::2]):
            durations[b["type"]] += b["time"] - a["time"]
            if a["phase"] == "search":
                late += max(0.0, b["time"] - max(a["time"], cutoff))
            if b["type"] == "failed":
                reason = b.get("reason", "unknown")
                failures[reason] = failures.get(reason, 0) + 1
        pending = now - self.pending["time"] if self.pending else 0.0
        if self.pending and self.pending["phase"] == "search":
            late += max(0.0, now - max(self.pending["time"], cutoff))
        elapsed = now - self.job["start"]
        return dict(
            head=self.head,
            phase=self.phase,
            committed=len(self.completed),
            pending=self.pending,
            latest=list(self.completed)[-1:] or [],
            events=len(self.events),
            start=self.job["start"],
            deadline=self.job["until"],
            elapsed=elapsed,
            attempt_seconds=durations,
            pending_seconds=pending,
            outside_attempts_seconds=max(
                0.0, elapsed - pending - sum(durations.values())
            ),
            failures=failures,
            search_overrun_seconds=late,
            search_remaining=max(0.0, cutoff - now) if self.phase == "search" else 0.0,
            remaining=max(0.0, self.job["until"] - now),
            reserve=self.job["reserve"],
            note="Wall seconds include downtime until recovery. Pending means uncommitted. Check the process separately. Closed runs report slack at completion.",
        )


@contextmanager
def writer(root, expected, *, design, prefix=None):
    """Only one cooperating writer. The OS releases its lock on process death."""
    if os.name != "posix":
        raise ValueError("A local POSIX filesystem is required for the writer")
    import fcntl

    with (root / "job.json").open("rb") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise ValueError("Another worker owns this run") from e
        run = Run(root, expected, prefix=prefix)
        if digest(design) != digest(run.job["design"]):
            raise ValueError("Changed design or dependencies")
        run.writable = True
        try:
            if run.pending:
                run._append("interrupted", run.pending["id"])
            yield run
        finally:
            run.writable = False


def bind(cmds):
    p = cmds.add_parser(
        "checkpoints",
        help="Verify a long-running Python experiment without loading its models",
    )
    p.add_argument("root", type=Path)
    p.add_argument("--expect", required=True)
    p.add_argument("--prefix", help="An earlier independently saved event receipt")
    p.add_argument(
        "--usage-ledger",
        type=Path,
        help="Record each attempt once in a dedicated local SQLite file outside the run",
    )


def main(a):
    if a.usage_ledger is None:
        report = Run(a.root, a.expect, prefix=a.prefix).report()
    else:
        from .usage import reconcile

        report = reconcile(a.root, a.expect, a.usage_ledger, prefix=a.prefix)
    print(json.dumps(report, indent=2))
