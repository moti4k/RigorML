"""One private job, with a durable development decision before the only audit."""

from contextlib import contextmanager
import json
import math
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import time

from ..arena.budget import duration, valid_limits
from .seal import encode, load, publish, sha

# User projects can invoke rigorml.py from outside the checkout. All job paths
# are absolute by the time a child starts. Resolve the package from its own tree.
CHECKOUT = Path(__file__).resolve().parents[2]
MODULE = "ml_system.auto.autopilot"
WORKER = "ml_system.auto.autowork"
STAGES = ("control", "research", "web", "search", "audit")
THREADS = ("OMP", "OPENBLAS", "MKL", "NUMEXPR")


def bind(cmds):
    group = cmds.add_parser(
        "unattended",
        help="Run a bounded CPU study through delivery on Linux, macOS or Windows (experimental)",
    )
    modes = group.add_subparsers(dest="operation", required=True)
    for name in ("start", "resume", "status", "stop", "finish"):
        p = modes.add_parser(name)
        p.add_argument("root", type=Path)
        if name in ("start", "resume"):
            p.add_argument(
                "--background", action="store_true", help="Detach from the terminal"
            )
        if name == "finish":
            p.add_argument(
                "--entry", nargs=3, action="append", metavar=("NAME", "SOURCE", "CSV")
            )
        if name == "start":
            p.add_argument(
                "--native-trials",
                type=int,
                default=0,
                help="Set aside this many proposals for original forecasts. Implies --hold.",
            )
            p.add_argument(
                "--native-time",
                type=duration,
                help="Protect this much fit time for original forecasts.",
            )
            p.add_argument("data", type=Path)
            p.add_argument("card", type=Path)
            p.add_argument(
                "--wall-seconds",
                "--wall",
                type=duration,
                required=True,
                help="Total elapsed limit including retries, e.g. 3d, 1w, 30d",
            )
            p.add_argument(
                "--reserve",
                type=duration,
                help="Time kept for final audit (default 30%%)",
            )
            p.add_argument(
                "--hold",
                action="store_true",
                help="Return the frozen development choice before opening the audit",
            )
            p.add_argument(
                "--public-topic",
                help="Only these words may be sent to Crossref and GitHub",
            )
            p.add_argument(
                "--effort", choices=("auto", "quality", "card", "fast"), default="auto"
            )


def read(path):
    return json.loads(path.read_bytes())


def store(root, state):
    path = root / "status.json"
    payload = encode(state)
    # A simultaneous Studio read may briefly prevent replacement on Windows.
    # Retry only that rename conflict. Keep the last complete status visible.
    for delay in (.005, .01, .02, .04, .08, .16, .32, None):
        try:
            publish(path, payload)
            return
        except PermissionError as error:
            if delay is None or getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)


def inputs(job):
    return {name: sha(job[name]) for name in ("card", "data")}


def implementation():
    from ..arena.bundle import implementation as arena
    from .project import implementation as project

    return dict(
        arena=arena(),
        project=project(),
        supervisor=sha(__file__),
        helpers={
            k: sha(Path(__file__).with_name(k + ".py"))
            for k in (
                "autowork",
                "windows",
                "inquiry",
                "__main__",
                "handoff",
                "open_search",
                "mechanisms",
            )
        },
    )


def initialize(a, root):
    from . import project

    if not valid_limits(a.wall_seconds, 0):
        raise ValueError("Choose a positive wall cap in seconds")
    reserve = getattr(a, "reserve", None)
    if reserve is None:
        reserve = a.wall_seconds * 0.30
    if not 0 < reserve < a.wall_seconds:
        raise ValueError("Reserve part of the window, leaving time for search")
    if not a.card.is_file() or not a.data.is_file():
        raise ValueError(
            "Provide a local task card and input file. For missing inputs use auto plan --data missing."
        )
    if a.public_topic is not None and (
        len(a.public_topic.strip()) < 3
        or not re.fullmatch(r"[\w .,+()-]{3,180}", a.public_topic)
    ):
        raise ValueError(
            "Provide 3–180 public search characters without credentials, paths or URLs"
        )
    job = dict(
        data=str(a.data.resolve(strict=True)),
        card=str(a.card.resolve(strict=True)),
        effort=a.effort,
        public_topic=a.public_topic,
        wall_seconds=a.wall_seconds,
        reserve_seconds=reserve,
        native_trials=getattr(a, "native_trials", 0),
        native_time=getattr(a, "native_time", None) or 0,
        hold=bool(getattr(a, "hold", False) or getattr(a, "native_trials", 0)),
    )
    job["inputs"] = inputs(job)
    card = load(a.card, job["inputs"]["card"])
    slots = job["native_trials"]
    protected = job["native_time"]
    if slots or protected:
        if (
            not (
                0 < slots <= card["trials"]
                and 0 < protected < min(card["seconds"], a.wall_seconds - reserve)
            )
            or card["domain"] == "market"
        ):
            raise ValueError(
                "Reserve both time and trials within the supervised task budget"
            )
    project.plan(
        dict(card, trials=card["trials"] - slots),
        effort="card" if a.effort == "auto" else a.effort,
    )
    job["implementation"] = implementation()
    job["started"] = time.time()
    job["deadline"] = job["started"] + a.wall_seconds
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    publish(root / "request.json", encode(job))
    store(
        root,
        dict(
            status="ready",
            request=sha(root / "request.json"),
            deadline=job["deadline"],
            attempts=[],
            completed={},
            skipped={},
            search_seconds=0.0,
            limits=dict(
                elapsed=a.wall_seconds,
                reserve=reserve,
                fit=card["seconds"],
                trials=card["trials"],
                native_trials=slots,
                native_time=protected,
                fit_window=min(a.wall_seconds - reserve, card["seconds"]),
                binding="card"
                if card["seconds"] < a.wall_seconds - reserve
                else "wall",
            ),
        ),
    )


def writer(root):
    path = root / ".lock"
    if path.is_symlink():
        raise OSError("Expected a regular study lock file")
    try:
        if os.name == "nt":
            from .windows import claim

            return claim(path)
        import fcntl

        f = path.open("a")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            f.close()
            raise
        return f
    except BlockingIOError as e:
        raise ValueError("A supervisor or training process is still active") from e


def child_options(lock):
    if os.name == "nt":
        # Win32 duplicates redirected standard handles into the child.
        return dict(stdin=lock, creationflags=subprocess.CREATE_NO_WINDOW)
    return dict(
        stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(lock.fileno(),)
    )


@contextmanager
def stage_scope(proc, folder):
    try:
        if os.name == "nt":
            from .windows import stage_job

            with stage_job(proc.pid):
                (folder / ".assigned").touch(exist_ok=False)
                yield
        else:
            yield
    finally:
        if proc.poll() is None:
            try:
                if os.name == "nt":
                    # Also cover assignment failure before the gate opens.
                    proc.kill()
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait()


def snapshot(root):
    s = read(root / "status.json")
    try:
        writer(root).close()
        s["active"] = False
    except ValueError:
        s["active"] = True
    if not s["active"] and s["status"] in ("starting", "running"):
        s["status"] = "interrupted"
    s["remaining_seconds"] = max(0, round(s["deadline"] - time.time(), 2))
    if "limits" in s:
        limits = s["limits"]
        active = 0
        if s["attempts"]:
            last = s["attempts"][-1]
            if "ended" not in last and last["stage"] in ("control", "search"):
                active = max(0, min(time.time(), last["until"]) - last["started"])
        if "review_started" in s:
            active += max(0, s.get("review_ended", time.time()) - s["review_started"])
        s["fit_remaining"] = max(
            0,
            min(
                limits["fit"] - s["search_seconds"] - active,
                s["remaining_seconds"] - limits["reserve"],
            ),
        )
        if s["status"] == "review":
            s["next"] = (
                "Use fit folds to test a different explanation, then submit all entries together or keep the incumbent."
                if "exchange" in s and "review_ended" not in s and s["fit_remaining"]
                else "Finish the already frozen choice."
            )
        if s["status"] == "complete":
            s["fit_remaining"] = 0
    return s


def check(root, state):
    job = load(root / "request.json", state["request"])
    if "native" not in state and (root / "native").exists():
        # The directory rename can precede the status write. Never reopen selection.
        if (
            state["status"] != "review"
            or "review_started" not in state
            or any(a["stage"] == "audit" for a in state["attempts"])
        ):
            raise ValueError("Missing native decision")
        state["native"] = read(root / "native" / "batch.json")
        state["review_ended"] = time.time()
    if "native" in state:
        from .handoff import verify

        verify(root, state)
    if state.get("status") == "complete" and "decision" not in state:
        raise ValueError("Missing development decision")
    if state["deadline"] != job["deadline"]:
        raise ValueError("Changed deadline")
    if inputs(job) != job["inputs"] or job["implementation"] != implementation():
        raise ValueError("Inputs or implementation changed. Keep this study intact.")
    for key, item in state["completed"].items():
        folder = root / item["directory"]
        load(folder / "result.json", item["digest"])
        for name, digest in item["files"].items():
            if sha(folder / name) != digest:
                raise ValueError(f"Changed {key} output")
    if "decision" in state or (root / "decision.json").exists():
        decision = select(root, state, load(Path(job["card"]), job["inputs"]["card"]))
        if (
            decision != read(root / "decision.json")
            or state.get("decision", decision) != decision
        ):
            raise ValueError("Changed development decision")
    if state.get("status") == "complete" and state.get("final") != action(
        root, state, "audit"
    ):
        raise ValueError("Changed final summary")
    return job


def action(root, state, stage):
    ref = state["completed"][stage]
    return load(root / ref["directory"] / "result.json", ref["digest"])


def select(root, s, card):
    # No audit artifacts or labels are inputs. Do not mix results across different starter sets.
    control = action(root, s, "control") if "control" in s["completed"] else None
    if "search" not in s["completed"]:
        if not control:
            raise ValueError("No frozen model available")
        return dict(stage="control", reason="No completed challenger", **control)
    trial = action(root, s, "search")
    if not control:
        return dict(stage="search", reason="Fixed historical simulation", **trial)
    direction = 1 if card["contract"]["metric"] in ("accuracy", "ndcg10") else -1
    if (
        trial["starter_signature"] != control["starter_signature"]
        or trial["starter"] != control["selected"]
        or not math.isclose(
            trial["starter_score"], control["check"], rel_tol=1e-8, abs_tol=1e-10
        )
    ):
        return dict(
            stage="control", reason="Incompatible starter comparison", **control
        )
    gain = direction * (trial["check"] - control["check"])
    if gain <= 0:
        return dict(stage="control", reason="No development improvement", **control)
    return dict(stage="search", reason="Guarded development improvement", **trial)


def charge(s, attempt, end, result):
    attempt.update(ended=end, outcome=result)
    if attempt["stage"] in ("control", "search"):
        s["search_seconds"] += max(0, end - attempt["started"])
    s.pop("worker", None)


def run_stage(root, lock, s, stage, until):
    num = len(s["attempts"]) + 1
    folder = root / f"{num:03d}-{stage}"
    row = dict(stage=stage, directory=folder.name, started=time.time(), until=until)
    s["attempts"].append(row)
    s.update(status="running", stage=stage)
    store(root, s)
    folder.mkdir(mode=0o700)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        VECLIB_MAXIMUM_THREADS="1",
        **{k + "_NUM_THREADS": "1" for k in THREADS},
    )
    with (folder / "worker.log").open("xb") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", WORKER, str(root)],
            cwd=CHECKOUT,
            env=env,
            stdout=log,
            stderr=log,
            **child_options(lock),
        )
        with stage_scope(proc, folder):
            s["worker"] = proc.pid
            store(root, s)
            while proc.poll() is None:
                if (root / "STOP").exists() or time.time() >= until:
                    break
                time.sleep(min(0.15, max(0.001, until - time.time())))
    end = time.time()
    result = (
        "stopped"
        if (root / "STOP").exists()
        else "timeout"
        if end >= until
        else (
            "done"
            if proc.returncode == 0
            else "crashed"
            if proc.returncode < 0
            else "failed"
        )
    )
    row["exit"] = proc.returncode
    charge(s, row, end, result)
    if result == "done":
        file = folder / "result.json"
        read(file)
        files = {
            f.relative_to(folder).as_posix(): sha(f)
            for f in folder.rglob("*")
            if f.is_file() and f.name not in ("worker.log", "result.json")
        }
        s["completed"][stage] = dict(
            directory=folder.name, digest=sha(file), files=files
        )
    store(root, s)
    return result


def supervise(root, lock, *, finish=False):
    s = read(root / "status.json")
    job = check(root, s)
    if s["status"] == "complete":
        return
    s.pop("error", None)
    card = load(Path(job["card"]), job["inputs"]["card"])
    card["trials"] -= job["native_trials"]
    market = card["domain"] == "market"
    if s["attempts"] and "ended" not in s["attempts"][-1]:
        last = s["attempts"][-1]
        charge(s, last, min(time.time(), last["until"]), "interrupted")
    end = job["deadline"]
    reserve = job["reserve_seconds"]
    for stage in STAGES:
        if stage in s["completed"] or stage in s["skipped"]:
            continue
        if (stage == "control" and market) or (
            stage == "web" and not job["public_topic"]
        ):
            continue
        if stage == "search" and not card["trials"]:
            continue
        if stage != "audit" and "decision" in s:
            continue
        if stage == "audit" and "decision" not in s:
            check(root, s)
            s["decision"] = select(root, s, card)
            if not (root / "decision.json").exists():
                publish(root / "decision.json", encode(s["decision"]))
            store(root, s)
        if stage == "audit" and job["hold"] and not finish:
            if job["native_trials"] and "review_started" not in s:
                s.update(
                    review_started=time.time(),
                    exchange=s["completed"]["control"]["directory"] + "/exchange",
                )
            s.update(status="review", stage="audit")
            return store(root, s)
        required = stage in ("control", "audit") or (market and stage == "search")
        while True:
            if (root / "STOP").exists():
                s.update(status="stopped", stage=stage)
                return store(root, s)
            now = time.time()
            until = end if stage == "audit" else end - reserve - job["native_time"]
            if stage in ("control", "search"):
                until = min(
                    until,
                    now + card["seconds"] - s["search_seconds"] - job["native_time"],
                )
            if stage in ("research", "web"):
                # The optional reading pass may not consume the entire remaining training window.
                until = min(now + (until - now) * 0.30, now + 35)
            if stage == "search" and not required:
                baseline = next(
                    a
                    for a in s["attempts"]
                    if a["stage"] == "control" and a.get("outcome") == "done"
                )
                if until - now < baseline["ended"] - baseline["started"]:
                    s["skipped"]["search"] = (
                        "Less time left than the measured baseline cost"
                    )
                    store(root, s)
                    break
            if until - now <= 0.25:
                outcome = "out-of-time"
            else:
                outcome = run_stage(root, lock, s, stage, until)
            if outcome == "done":
                break
            if outcome == "stopped":
                s.update(status="stopped", stage=stage)
                return store(root, s)
            if (
                outcome == "crashed"
                and sum(
                    a["stage"] == stage and a.get("outcome") == "crashed"
                    for a in s["attempts"]
                )
                == 1
            ):
                continue
            if required:
                raise ValueError(
                    f"{stage} {outcome}. Inspect status.json and the stage log."
                )
            s["skipped"][stage] = outcome
            store(root, s)
            break
    check(root, s)
    final = action(root, s, "audit")
    s.update(
        status="complete",
        stage="complete",
        final=final,
        report=s["completed"]["audit"]["directory"] + "/report.md",
        ended=time.time(),
    )
    store(root, s)


def execute(root, lock, *, finish=False):
    try:
        supervise(root, lock, finish=finish)
    except BaseException as e:
        s = read(root / "status.json")
        if s["status"] != "complete":
            s.update(status="failed", error=str(e)[:500])
            store(root, s)
        raise


def main(a):
    if os.name not in ("posix", "nt"):
        raise ValueError("Unsupported supervisor platform")
    root = a.root.resolve()
    if a.operation == "start":
        initialize(a, root)
    if a.operation == "stop":
        if read(root / "status.json")["status"] != "complete":
            (root / "STOP").touch()
    if a.operation in ("start", "resume", "finish"):
        with writer(root) as lock:
            s = read(root / "status.json")
            if a.operation == "finish" and s["status"] != "complete":
                job = check(root, s)
                if (
                    not job["hold"]
                    or "decision" not in s
                    or not (root / "decision.json").is_file()
                ):
                    raise ValueError("Finish requires a held decision")
                if getattr(a, "entry", None):
                    from .handoff import pin

                    pin(root, job, s, a.entry)
                if "review_started" in s:
                    s.setdefault("review_ended", time.time())
                store(root, s)
                (root / "STOP").unlink(missing_ok=True)
            if a.operation == "resume":
                check(root, s)
                (root / "STOP").unlink(missing_ok=True)
            if s["status"] == "complete":
                print(json.dumps(s, ensure_ascii=False, indent=2))
                return
            if getattr(a, "background", False):
                s.pop("error", None)
                s.pop("worker", None)
                s.update(status="starting")
                store(root, s)
                with (root / "supervisor.log").open("ab") as log:
                    p = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            MODULE,
                            str(root),
                            "0" if os.name == "nt" else str(lock.fileno()),
                        ],
                        cwd=CHECKOUT,
                        **child_options(lock),
                        stdout=log,
                        stderr=log,
                    )
                print(
                    json.dumps(
                        dict(
                            supervisor=p.pid,
                            limits=s["limits"],
                            request=read(root / "status.json")["request"],
                        )
                    )
                )
                return
            execute(root, lock, finish=a.operation == "finish")
    print(json.dumps(snapshot(root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    with (
        sys.stdin.buffer if os.name == "nt" else os.fdopen(int(sys.argv[2]), "a")
    ) as handle:
        execute(Path(sys.argv[1]), handle)
