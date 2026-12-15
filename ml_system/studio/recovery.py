"""Resumable, opt-in steps for a local trusted Studio command.

One SQLite transaction owns a whole step. A killed writer loses the in-flight
step. Keep step functions free of external side effects. State is opaque bytes.
"""

from contextlib import contextmanager, closing
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sqlite3
import time

from . import pilot
from .runtime import emit


def _digest(data):
    return sha256(data).hexdigest()


def _manifest(config, files, steps, metric, state_bytes, cache_bytes):
    if (
        not isinstance(config, dict)
        or not files
        or not metric.strip()
        or any(type(n) is not int or n < 1 for n in (steps, state_bytes))
        or type(cache_bytes) is not int
        or cache_bytes < 0
    ):
        raise ValueError(
            "Specify input files, positive steps, state allowance and a cache limit"
        )
    inputs = {}
    for name, file in files.items():
        h = sha256()
        with Path(file).open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                h.update(block)
        inputs[name] = h.hexdigest()
    body = json.dumps(
        dict(
            schema=1,
            config=config,
            inputs=inputs,
            steps=steps,
            metric=metric,
            state=state_bytes,
            cache=cache_bytes,
        ),
        allow_nan=False,
        sort_keys=True,
    )
    return body, _digest(body.encode())


def register(root, config, files, *, steps, metric, state_bytes, cache_bytes=0):
    """Use a fresh private directory and retain the returned registration hash."""
    body, key = _manifest(config, files, steps, metric, state_bytes, cache_bytes)
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    with closing(sqlite3.connect(root / "steps.sqlite")) as db, db:
        db.execute("CREATE TABLE registration (body TEXT NOT NULL)")
        db.execute(
            "CREATE TABLE latest (id INTEGER PRIMARY KEY CHECK(id=1), n INTEGER, state BLOB, digest TEXT)"
        )
        db.execute(
            "CREATE TABLE history (n INTEGER PRIMARY KEY, score REAL, digest TEXT)"
        )
        db.execute(
            "CREATE TABLE cache (name TEXT PRIMARY KEY, content BLOB, digest TEXT)"
        )
        db.execute("INSERT INTO registration VALUES (?)", (body,))
    return key


class Session:
    def __init__(self, db, spec):
        self.db = db
        self.spec = spec

    def bytes_used(self):
        return self.db.execute(
            "SELECT COALESCE(SUM(length(content)),0) FROM cache"
        ).fetchone()[0]

    def cache(self, name, make):
        """Store only explicitly requested, reproducible bytes. Refuse oversize entries."""
        if not isinstance(name, str) or not name.strip() or len(name) > 200:
            raise ValueError("Invalid cache key")
        row = self.db.execute(
            "SELECT content,digest FROM cache WHERE name=?", (name,)
        ).fetchone()
        if row:
            content, digest = row
            if _digest(content) != digest:
                raise ValueError("Corrupt derived data")
            return content
        data = make()
        if not isinstance(data, bytes) or not data:
            raise ValueError("Expected nonempty derived bytes")
        if self.bytes_used() + len(data) > self.spec["cache"]:
            raise pilot.BudgetExceeded("Derived cache allowance exceeded")
        self.db.execute("INSERT INTO cache VALUES (?,?,?)", (name, data, _digest(data)))
        return data

    def clear_cache(self):
        """Only this registration's derived entries. Keeps the training state and history."""
        self.db.execute("DELETE FROM cache")

    def read(self):
        row = self.db.execute("SELECT n,state,digest FROM latest").fetchone()
        n, tail = self.db.execute("SELECT count(*),max(n) FROM history").fetchone()
        if row is None and not n:
            return 0, None
        if (
            not row
            or not n
            or tail != n
            or n != row[0]
            or n > self.spec["steps"]
            or _digest(row[1]) != row[2]
        ):
            raise ValueError("Incomplete checkpoint")
        if self.db.execute("SELECT digest FROM history WHERE n=?", (n,)).fetchone() != (
            row[2],
        ):
            raise ValueError("Checkpoint does not match last committed step")
        return row[:2]

    def commit(self, n, data, score):
        if not isinstance(data, bytes) or not data or not math.isfinite(score):
            raise ValueError("Return nonempty checkpoint bytes and a finite metric")
        if len(data) > self.spec["state"]:
            raise pilot.BudgetExceeded("Checkpoint allowance exceeded")
        digest = _digest(data)
        self.db.execute("INSERT INTO history VALUES(?,?,?)", (n, score, digest))
        self.db.execute(
            "INSERT OR REPLACE INTO latest VALUES (1,?,?,?)", (n, data, digest)
        )
        self.db.commit()

    def summary(self):
        n, state = self.read()
        return dict(
            step=n,
            state_bytes=len(state or b""),
            state_sha256=_digest(state) if state else None,
            cache_bytes=self.bytes_used(),
            scores=[
                v for (v,) in self.db.execute("SELECT score FROM history ORDER BY n")
            ],
        )


@contextmanager
def session(root, expected, config, files):
    path = Path(root) / "steps.sqlite"
    if not path.is_file() or path.is_symlink() or Path(root).is_symlink():
        raise ValueError("Missing or linked registration")
    with (
        closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=0)
        ) as db,
        db,
    ):
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        (body,) = db.execute("SELECT body FROM registration").fetchone()
        spec = json.loads(body)
        _, key = _manifest(
            config, files, spec["steps"], spec["metric"], spec["state"], spec["cache"]
        )
        if key != expected or _digest(body.encode()) != expected:
            raise ValueError("Changed registration, configuration, code or input")
        yield Session(db, spec)


def run(root, expected, config, files, step, *, seconds, ram_gib, until=None):
    """step(index, previous_bytes_or_None, session) -> (new_bytes, score).

    Revalidate inputs on every invocation. Re-read the last durable state
    under the write lock at each step. Studio output is best effort.
    """
    deadline = time.monotonic() + pilot.positive(seconds, "seconds")
    memory = pilot.positive(ram_gib, "RAM")
    if os.environ.get("RIGORML_RAM_GIB"):
        memory = min(
            memory, pilot.positive(float(os.environ["RIGORML_RAM_GIB"]), "Studio RAM")
        )
    with (
        pilot.Watch(deadline, memory) as watch,
        session(root, expected, config, files) as job,
    ):
        limit = job.spec["steps"] if until is None else until
        if type(limit) is not int or not 1 <= limit <= job.spec["steps"]:
            raise ValueError("Invalid stopping step")
        while True:
            watch.check(sample=True)
            index, state = job.read()
            if index >= limit:
                return job.summary()
            next_state, score = step(index + 1, state, job)
            job.commit(index + 1, next_state, float(score))
            emit(index + 1, job.spec["metric"], float(score), stage="Checkpoint")
            job.db.execute("BEGIN IMMEDIATE")
