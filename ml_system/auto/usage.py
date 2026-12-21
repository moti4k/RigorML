"""One local accounting destination for retried checkpoint deliveries."""

from contextlib import closing
from pathlib import Path
import sqlite3

from .stages import Run


def reconcile(root, expected, ledger, *, prefix=None):
    """Project a verified history into one durable local SQLite file.

    A collector can run after a worker exits or while it is running. Each
    terminal event has one position, including failures and interruptions.
    Retain the same receiver on migration. Never sum returned snapshots.
    """
    ledger = Path(ledger)
    if ledger.is_symlink() or ledger.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("Keep the ledger outside the run on a trusted local disk")
    # Verify the full history and saved model bytes before opening a destination.
    run = Run(root, expected, prefix=prefix)
    report = run.report()
    rows = [
        (i, start["id"], start["phase"], end["type"], end["time"] - start["time"])
        for i, (start, end) in enumerate(zip(run.events[::2], run.events[1::2]), 1)
    ]
    with closing(sqlite3.connect(ledger, isolation_level=None)) as db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables and tables != {"usage_heads", "usage_attempts"}:
            raise ValueError("Choose a dedicated RigorML usage ledger")
        db.execute("""CREATE TABLE IF NOT EXISTS usage_heads (
            job TEXT PRIMARY KEY, head TEXT NOT NULL, events INTEGER NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS usage_attempts (
            job TEXT NOT NULL, ordinal INTEGER NOT NULL, step TEXT NOT NULL,
            phase TEXT NOT NULL, outcome TEXT NOT NULL, seconds REAL NOT NULL,
            PRIMARY KEY(job, ordinal)
        )""")
        db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS usage_completed
            ON usage_attempts(job, step) WHERE outcome='done'""")
        old = db.execute(
            "SELECT head, events FROM usage_heads WHERE job=?", (expected,)
        ).fetchone()
        prior = db.execute(
            """SELECT ordinal, step, phase, outcome, seconds FROM usage_attempts
               WHERE job=? ORDER BY ordinal""",
            (expected,),
        ).fetchall()
        if old:
            head, count = old
            if count > len(run.events) or run.receipts[count] != head:
                raise ValueError("Rollback or fork against retained usage history")
            if prior != rows[:count // 2]:
                raise ValueError("Usage records disagree with verified history")
        elif prior:
            raise ValueError("Missing usage receipt")
        added = rows[len(prior):]
        if old != (run.head, len(run.events)):
            db.executemany(
                "INSERT INTO usage_attempts VALUES (?, ?, ?, ?, ?, ?)",
                ((expected, *row) for row in added),
            )
            db.execute(
                """INSERT INTO usage_heads VALUES (?, ?, ?)
                   ON CONFLICT(job) DO UPDATE SET head=excluded.head, events=excluded.events""",
                (expected, run.head, len(run.events)),
            )
        db.commit()
    report["usage"] = dict(
        job=expected,
        new_attempts=len(added),
        new_completed=sum(row[3] == "done" for row in added),
        total_attempts=len(rows),
        total_completed=len(run.completed),
    )
    return report
