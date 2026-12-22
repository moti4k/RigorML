"""One private Studio per project. Only a local CLI can publish attachments or events."""

import argparse
from contextlib import contextmanager, closing, redirect_stderr
from contextvars import ContextVar
from hashlib import sha256
import http.client
import io
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import subprocess
import sys
import threading
import time

CHECKOUT = Path(__file__).resolve().parents[2]
CURRENT = ContextVar("studio_run", default=None)
STAGES = ("plan", "review", "eda", "research", "experiment", "training", "validation", "delivery")
AUTO = {
    "brief": "plan",
    "track": "plan",
    "continue": "review",
    "scout": "research",
    "graph": "research",
    "shortlist": "experiment",
    "verify": "validation",
    "run": "training",
    "unattended": "training",
    "team": "plan",
    "allocate": "plan",
}
CATEGORIES = {
    "eda": "eda",
    "research": "research",
    "papers": "research",
    "methods": "research",
    "ideas": "research",
    "brief": "plan",
    "studio": "training",
    "fit": "training",
    "compare": "validation",
    "audit": "validation",
    "investigate": "eda",
    "forecast": "training",
    "evidence": "research",
    "solutions": "research",
    "notebooks": "research",
    "index": "research",
    "study": "research",
    "submission": "delivery",
    "predict": "delivery",
    "lab": "training",
    "verify": "validation",
}
IDLE = 3600
RECENT = 80


def directory():
    # Keep even a review of the current directory free from generated files.
    name = os.environ.get("RIGORML_TASK", "")
    scope = os.path.normcase(str(Path.cwd().resolve())) + "\0" + name
    key = sha256(scope.encode("utf-8", "surrogatepass")).hexdigest()[:32]
    root = Path.home() / ".rigorml" / "sessions" / key
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.is_symlink() or (
        os.name == "posix" and (root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077)
    ):
        raise ValueError("Studio requires a private project directory")
    return root


@contextmanager
def database(root, *, write=False):
    path = root / "session.sqlite"
    if path.is_symlink():
        raise ValueError("Unexpected session link")
    with closing(sqlite3.connect(path, timeout=3)) as db, db:
        if write:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS options (name TEXT PRIMARY KEY, value TEXT)")
            db.execute(
                """CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, stage TEXT, command TEXT, status TEXT, started REAL,
                updated REAL, details TEXT)"""
            )
        yield db


def put(db, name, value):
    db.execute(
        "INSERT OR REPLACE INTO options VALUES (?,?)", (name, json.dumps(value, allow_nan=False))
    )


def get(db, name):
    item = db.execute("SELECT value FROM options WHERE name=?", (name,)).fetchone()
    return json.loads(item[0]) if item else None


def attach(root, **parts):
    with database(root, write=True) as db:
        for name, value in parts.items():
            if value is not None:
                put(db, name, str(value.absolute()) if isinstance(value, Path) else value)


def record(root, stage, command, status, details, event=None):
    now = time.time()
    data = json.dumps(details, allow_nan=False)
    if len(data) > 32768:
        raise ValueError("Studio summary too large")
    with database(root, write=True) as db:
        if event is not None:
            db.execute(
                "UPDATE events SET status=?,updated=?,details=? WHERE id=?",
                (status, now, data, event),
            )
            return event
        return db.execute(
            "INSERT INTO events(stage,command,status,started,updated,details) VALUES (?,?,?,?,?,?)",
            (stage, command, status, now, now, data),
        ).lastrowid


def snapshot(root):
    with database(root) as db:
        db.execute("BEGIN")
        refs = {k: Path(v) for k in ("study", "plan", "panel", "queue") if (v := get(db, k))}
        if (pending := get(db, "pending")) and (Path(pending) / "status.json").is_file():
            refs["study"] = Path(pending)
        if "queue" in refs and not (refs["queue"] / "queue.db").is_file():
            refs.pop("queue")
        if review := get(db, "review"):
            refs["review"] = (Path(review[0]), review[1], False)
        series = get(db, "coverage")
        count = db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        rows = db.execute(
            """SELECT id,stage,command,status,started,updated,details
          FROM events ORDER BY updated DESC,id DESC LIMIT ?""",
            (RECENT,),
        )
        events = [
            dict(id=i, stage=s, command=c, status=status, started=a, updated=b, **json.loads(d))
            for i, s, c, status, a, b, d in rows
        ]
    feed = dict(total=count, events=events)
    if series:
        from .coverage import snapshot as read_coverage

        feed["coverage"] = read_coverage(series)
    return refs, feed


def healthy(viewer):
    if not viewer or not viewer["port"]:
        return False
    conn = http.client.HTTPConnection("127.0.0.1", viewer["port"], timeout=0.6)
    try:
        conn.request("GET", "/api/session")
        response = conn.getresponse()
        return response.status == 200 and json.loads(response.read(256)) == viewer["id"]
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def url(port, lang=None):
    return f"http://127.0.0.1:{port}/" + ("?lang=" + lang if lang else "")


def launch(root):
    """Claim the launch transactionally. A concurrent caller waits for the same viewer."""
    deadline = time.monotonic() + 8
    child = None
    while True:
        with database(root, write=True) as db:
            prior = get(db, "viewer")
        if healthy(prior):
            return prior["port"]
        if child is not None and child.poll() is not None:
            raise OSError("Studio exited before startup. Check Python with session status.")
        if time.monotonic() >= deadline:
            raise TimeoutError("Studio did not answer on loopback")
        if not prior or prior["port"] or not 0 <= time.time() - prior["at"] < 6:
            with database(root, write=True) as db:
                if prior != get(db, "viewer"):
                    continue
                ident = secrets.token_hex(16)
                put(db, "viewer", dict(id=ident, at=time.time(), port=None))
                env = dict(os.environ, RIGORML_STUDIO="off")
                env.pop("PYTHONPATH", None)
                opts = (
                    dict(
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                        | subprocess.DETACHED_PROCESS
                    )
                    if os.name == "nt"
                    else dict(start_new_session=True)
                )
                child = subprocess.Popen(
                    [sys.executable, "-m", "ml_system.studio.session", str(root), ident],
                    cwd=CHECKOUT,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    **opts,
                )
        time.sleep(0.06)


class Project:
    def __init__(self, root, ident):
        self.root = root
        self.ident = ident
        self.last = time.monotonic()

    def read(self):
        self.last = time.monotonic()
        return snapshot(self.root)


def serve(root, ident):
    from collections import deque
    from . import server, runtime, probe

    stop = threading.Event()
    streams = {"Local": deque(maxlen=240)}
    project = Project(root, ident)
    home = runtime.dbdir(root / "queue")
    with server.make_server(home, 0, streams, False, project=project) as web:
        with database(root, write=True) as db:
            current = get(db, "viewer")
            if not current or current["id"] != ident:
                return
            put(db, "viewer", dict(current, port=web.server_port))
        threading.Thread(
            target=server.monitor,
            args=(streams["Local"], lambda: probe.sample(home, first=True), 3, stop),
            daemon=True,
        ).start()
        threading.Thread(target=web.serve_forever, daemon=True).start()
        try:
            while not stop.wait(2):
                with database(root, write=True) as db:
                    viewer = get(db, "viewer")
                    if not viewer or viewer["id"] != ident:
                        break
                    if time.monotonic() - project.last > IDLE:
                        changed = db.execute("SELECT MAX(updated) FROM events").fetchone()[0]
                        if changed and time.time() - changed < IDLE:
                            continue
                        put(db, "viewer", None)
                        break
        finally:
            stop.set()
            web.shutdown()


def publish(**details):
    """Record aggregate, explicitly selected results only. Never copy stdout or argv."""
    if active := CURRENT.get():
        active["details"].update(details)


def connect(**parts):
    if active := CURRENT.get():
        try:
            attach(active["root"], **parts)
        except (OSError, ValueError, sqlite3.Error):
            print("Studio could not attach the new results.", file=sys.stderr)


def attachment_args(args):
    # Reuse the parsers. Keep the supervisor and frozen training code byte-for-byte unchanged.
    if (
        len(args) < 2
        or args[0] != "auto"
        or args[1] not in ("continue", "brief", "track", "unattended")
    ):
        return None
    from importlib import import_module

    cli = argparse.ArgumentParser()
    name = {"continue": "continuation", "unattended": "autopilot"}.get(args[1], args[1])
    import_module("ml_system.auto." + name).bind(cli.add_subparsers(dest="action"))
    return cli.parse_args(args[1:])


def after_auto(args, spec):
    if not spec:
        if len(args) >= 3 and args[0] == "auto" and args[1] in ("run", "verify"):
            from .study import local

            root = Path(args[2])
            if (root / "complete.json").is_file():
                proof = local(root, "complete.json")
                result = local(root, "summary.json", proof["summary.json"])
                publish(metric=result["metric"], value=result["score"], receipt=result["receipt"])
        return
    if spec.action == "track":
        connect(plan=spec.root)
    elif spec.action in ("brief", "continue"):
        parts = dict(plan=spec.track)
        if spec.action == "continue" and spec.save:
            from ..auto.seal import sha

            parts["review"] = [str(spec.save.absolute()), sha(spec.save)]
        connect(**parts)
    elif spec.action == "unattended" and (spec.root / "status.json").is_file():
        connect(study=spec.root, pending="")
        publish(operation=spec.operation)


@contextmanager
def observe(args, commands):
    """Keep the original CLI return value, errors, signals and JSON stream intact."""
    command = args[0] if args else ""
    if (
        command == "studio"
        and "--home" not in args
        and not any(a.startswith("--home=") for a in args)
        and not any(k in args for k in ("--help", "-h"))
    ):
        try:
            os.environ["RIGORML_QUEUE_HOME"] = str(directory() / "queue")
        except (OSError, ValueError) as exc:
            # Never operate on a different queue if a project directory is unavailable.
            raise SystemExit(f"Use studio --home with an explicit queue: {exc}") from exc
    if (
        command not in set(commands) | {"brief", "doctor"}
        or command == "session"
        or any(k in args for k in ("--help", "-h"))
        or (command == "studio" and ("serve" in args or len(args) == 1))
    ):
        yield
        return
    os.environ["RIGORML_STUDIO"] = "off"  # child trainers must not launch separate viewers
    active = None
    try:
        root = directory()
        if command != "doctor":
            sub = args[1] if len(args) > 1 else ""
            stage = (
                AUTO.get(sub, "experiment")
                if command == "auto"
                else CATEGORIES.get(command, "experiment")
            )
            label = command + " " + sub if command == "auto" and sub in AUTO else command
            event = record(root, stage, label, "running", {})
            active = dict(root=root, event=event, details={})
        print("RigorML Studio · " + url(launch(root)), file=sys.stderr, flush=True)
    except Exception as exc:
        print("Studio unavailable · " + str(exc), file=sys.stderr)
    token = CURRENT.set(active)
    spec = None
    if active:
        try:
            with redirect_stderr(io.StringIO()):
                spec = attachment_args(args)
            if (
                spec
                and spec.action == "unattended"
                and (
                    (spec.operation == "start" and not spec.root.exists())
                    or (spec.operation != "start" and (spec.root / "status.json").is_file())
                )
            ):
                if spec.operation == "start":
                    connect(pending=spec.root)
                else:
                    connect(study=spec.root, pending="")
        except (Exception, SystemExit):  # The actual command reports its own argument errors.
            pass
    status = "done"
    try:
        yield
    except BaseException as exc:
        if not isinstance(exc, SystemExit) or exc.code not in (0, None):
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        raise
    finally:
        if active and status == "done":
            try:
                after_auto(args, spec)
                if spec and spec.action == "unattended" and getattr(spec, "background", False):
                    status = "launched"
            except Exception:  # Never change an experiment's exit status on a presentation failure.
                print("Studio could not read the finished report.", file=sys.stderr)
        if active and status != "done" and spec and getattr(spec, "operation", None) == "start":
            try:
                with database(root, write=True) as db:
                    if get(db, "pending") == str(spec.root.absolute()):
                        put(db, "pending", None)
            except (OSError, sqlite3.Error):
                pass
        CURRENT.reset(token)
        if active:
            try:
                record(root, stage, label, status, active["details"], event)
            except (OSError, TypeError, ValueError, sqlite3.Error):
                print("Studio could not record the result.", file=sys.stderr)


def line(text):
    if not text.strip() or len(text) > 260 or not text.isprintable():
        raise argparse.ArgumentTypeError("Use 1–260 printable characters")
    return text


def main():
    parser = argparse.ArgumentParser(prog="rigorml session", description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    open_view = subs.add_parser("open", help="Start or reuse this project's read-only viewer")
    open_view.add_argument("--lang", choices=("ru", "en"))
    for name in ("plan", "study", "review", "panel"):
        open_view.add_argument("--" + name, type=Path)
    open_view.add_argument("--review-receipt")
    subs.add_parser("status", help="Check this project's viewer")
    subs.add_parser("close", help="Stop this viewer only, preserving jobs and history")
    result = subs.add_parser(
        "result", help="Read the checked study result without launching a viewer"
    )
    result.add_argument("--study", type=Path, help="Defaults to the active project study")
    result.add_argument("--expect-request", help="Original request SHA256")
    result.add_argument("--expect-report", help="Original report SHA256")
    coverage = subs.add_parser("coverage", help="Follow a scheduled study's aggregate counts")
    coverage.add_argument("file", type=Path, nargs="?")
    coverage.add_argument("--label", type=line)
    coverage.add_argument("--planned", type=int)
    coverage.add_argument("--minimum", help="Required coverage fraction, e.g. 0.95")
    coverage.add_argument("--stale-minutes", type=int)
    coverage.add_argument("--clear", action="store_true")
    note = subs.add_parser("note", help="Publish a short native research update")
    note.add_argument("stage", choices=STAGES)
    note.add_argument("label", type=line)
    note.add_argument("--next", type=line)
    note.add_argument("--status", choices=("running", "done", "blocked", "failed"), default="done")
    note.add_argument("--metric", type=line)
    note.add_argument("--value", type=float)
    note.add_argument("--baseline", type=float)
    note.add_argument("--direction", choices=("min", "max"))
    a = parser.parse_args()
    try:
        if a.action == "result":
            from .outcomes import result as read_result

            study = a.study
            if study is None:
                root = directory()
                with database(root, write=True):
                    pass
                study = snapshot(root)[0].get("study")
            if not study or study.is_symlink() or not study.is_dir():
                parser.error("Supply --study DIR or connect an unattended study")
            data = read_result(study, a.expect_request)
            if a.expect_report is not None and data.get("report") != a.expect_report:
                parser.error("Missing or unexpected study report")
            print(json.dumps(data, allow_nan=False))
            return
        root = directory()
        if a.action == "status":
            with database(root, write=True) as db:
                viewer = get(db, "viewer")
            up = healthy(viewer)
            data = dict(online=up, url=url(viewer["port"]) if up else None)
        elif a.action == "close":
            attach_close(root)
            data = dict(online=False)
        else:
            if a.action == "coverage":
                from .coverage import snapshot as read_coverage

                options = (a.file, a.label, a.planned, a.minimum)
                if a.clear:
                    if any(x is not None for x in (*options, a.stale_minutes)):
                        parser.error("Use --clear alone")
                    with database(root, write=True) as db:
                        put(db, "coverage", None)
                    print(json.dumps({"attached": False}))
                    return
                if any(x is None for x in options):
                    parser.error("Use FILE --label NAME --planned N --minimum FRACTION")
                spec = dict(
                    file=str(a.file.absolute()),
                    label=a.label,
                    planned=a.planned,
                    minimum=a.minimum,
                    stale_minutes=60 if a.stale_minutes is None else a.stale_minutes,
                )
                counts = read_coverage(spec)
                if counts.get("error"):
                    parser.error(
                        "Check the snapshot time, counts, planned total and coverage threshold"
                    )
                attach(root, coverage=spec)
                print(json.dumps(dict(online=True, url=url(launch(root)), coverage=counts)))
                return
            if a.action == "open":
                if bool(a.review) != bool(a.review_receipt):
                    parser.error("Provide the review and its digest together")
                refs = {}
                if a.review:
                    from . import review

                    if review.snapshot((a.review, a.review_receipt, False)).get("error"):
                        parser.error("Invalid review or digest")
                    refs["review"] = [str(a.review.absolute()), a.review_receipt]
                for k in ("study", "plan", "panel"):
                    path = getattr(a, k)
                    if path is not None:
                        if path.is_symlink() or not (
                            path.is_file() if k == "panel" else path.is_dir()
                        ):
                            parser.error("Missing or invalid attachment")
                        refs[k] = path
                if a.study:
                    refs["pending"] = ""
                attach(root, **refs)
            else:
                if bool(a.metric) != (a.value is not None) or (
                    (a.baseline is not None or a.direction) and not a.metric
                ):
                    parser.error("Supply --metric and --value together")
                if any(v is not None and not math.isfinite(v) for v in [a.value, a.baseline]):
                    parser.error("Non-finite measurement")
                if a.baseline is not None and not a.direction:
                    parser.error("Choose --direction min or max for a baseline")
                record(
                    root,
                    a.stage,
                    "note",
                    a.status,
                    dict(
                        label=a.label,
                        next=a.next,
                        metric=a.metric,
                        value=a.value,
                        baseline=a.baseline,
                        direction=a.direction,
                    ),
                )
            data = dict(online=True, url=url(launch(root), getattr(a, "lang", None)))
        print(json.dumps(data))
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))


def attach_close(root):
    with database(root, write=True) as db:
        put(db, "viewer", None)


if __name__ == "__main__":
    serve(Path(sys.argv[1]), sys.argv[2])
