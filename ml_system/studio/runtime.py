"""Only the CLI can register a workload. The queue contains no shell instructions."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import uuid

try:
    import psutil
except ImportError:
    psutil = None  # The read-only project viewer can run without the queue dependencies.

from ..arena import budget
from .probe import sample, tree
from . import insights, schedule

MODES = {"background": (0.25, 0.35, 1), "balanced": (0.60, 0.65, 2), "maximum": (0.95, 0.85, 4)}
ROOT = Path(__file__).resolve().parents[2]


def fingerprint(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def request(threads=1, ram=1, scratch=0.1, vram=0):
    if (
        type(threads) is not int
        or threads < 1
        or ram <= 0
        or not all(math.isfinite(x) and x >= 0 for x in (ram, scratch, vram))
    ):
        raise ValueError("Check positive threads, RAM and nonnegative scratch and VRAM")
    return dict(threads=threads, ram=ram, scratch=scratch, vram=vram)


def limits(threads, ram, slots, busy):
    """Absolute per-queue reservations for a user-defined scheduling mode."""
    if (
        type(threads) is not int
        or threads < 1
        or type(slots) is not int
        or not 1 <= slots <= 4
        or type(ram) not in (int, float)
        or not math.isfinite(ram)
        or ram <= 0
        or type(busy) not in (int, float)
        or not 0 < busy <= 100
    ):
        raise ValueError("Provide positive threads and RAM, 1–4 slots and a CPU threshold up to 100")
    return dict(threads=threads, ram=ram, slots=slots, busy=busy)


def admit(host, active, ask, mode, reserve):
    """Soft reservations. Allow for the entire outstanding request, even during startup."""
    if isinstance(mode, dict):
        slots = mode["slots"]
        threads = min(host["cores"], mode["threads"])
        memory = mode["ram"]
        busy = mode["busy"]
    else:
        cpu, ram, slots = MODES[mode]
        threads = max(1, int(host["cores"] * cpu))
        memory = host["ram"] * ram
        busy = 85 if mode == "balanced" else 70
    if len(active) >= slots:
        return "Worker slots occupied", None
    if sum(a["threads"] for a in active) + ask["threads"] > threads:
        return "CPU thread budget", None
    if mode != "maximum" and host["cpu"] >= busy:
        return "Host CPU busy", None
    used = sum(a["ram"] for a in active)
    if used + ask["ram"] > min(memory, host["available"] - 0.5):
        return "Available RAM", None
    if sum(a["scratch"] for a in active) + ask["scratch"] + reserve > host["free"]:
        return "Free disk reserve", None
    if ask["vram"]:
        for gpu in host["gpus"]:
            if (
                gpu["uuid"] not in [a.get("gpu") for a in active]
                and gpu["total"]
                and gpu["used"] is not None
                and gpu["total"] - gpu["used"] >= ask["vram"]
                and gpu["busy"] is not None
                and gpu["busy"] < 15
            ):
                return "", gpu["uuid"]
        return "No idle NVIDIA GPU with enough VRAM", None
    return "", None


def dbdir(home):
    home = Path(home).expanduser().resolve()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix" and (home.stat().st_uid != os.getuid() or home.stat().st_mode & 0o077):
        raise ValueError("Choose a private Studio directory owned by you and accessible only to you")
    with connect(home) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            """CREATE TABLE IF NOT EXISTS jobs (
             id TEXT PRIMARY KEY, label TEXT, kind TEXT, status TEXT, created REAL, started REAL, ended REAL,
             owner INTEGER, born REAL, pid INTEGER, child_born REAL, note TEXT DEFAULT '',
             spec TEXT, gpu TEXT, peak REAL DEFAULT 0, cpu REAL DEFAULT 0, progress TEXT DEFAULT '{}')"""
        )
        db.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)")
        columns = {r[1] for r in db.execute("PRAGMA table_info(jobs)")}
        for name in ("priority", "held"):
            if name not in columns:
                db.execute(f"ALTER TABLE jobs ADD COLUMN {name} INTEGER NOT NULL DEFAULT 0")
        db.execute("CREATE TABLE IF NOT EXISTS workers (id TEXT PRIMARY KEY, ts REAL)")
    return home


def set_depth(spec, config, mode):
    workers = 1
    if mode == "quality" and config["domain"] != "market":
        # Conservative concurrency ceiling, not a measured model footprint.
        workers = max(1, min(3, spec["threads"], int(spec["ram"] / 1.25)))
    spec["effort"] = budget.allocation(config, spec["policy"], mode, workers)
    spec["modes"] = budget.options(config, spec["policy"])


def arrange(home, key, action):
    """Only queued Arena runs can move. A simultaneous claim takes precedence."""
    with connect(home) as db:
        db.execute("BEGIN IMMEDIATE")
        if action in budget.MODES:
            row = db.execute(
                "SELECT spec FROM jobs WHERE id=? AND status='queued' AND kind='arena'", (key,)
            ).fetchone()
            if not row:
                raise ValueError("Only queued Arena runs can change depth")
            spec = json.loads(row[0])
            card = home / key / "card.json"
            if spec.get("relay") or not card.is_file() or fingerprint(card) != spec["card"]:
                raise ValueError("Cannot change a relay ticket or modified run")
            set_depth(spec, json.loads(card.read_bytes()), action)
            spec.pop("estimate", None)
            db.execute("UPDATE jobs SET spec=?,note='' WHERE id=?", (json.dumps(spec), key))
            return
        change = {
            "first": "priority=(SELECT COALESCE(MAX(priority),0)+1 FROM jobs WHERE status='queued')",
            "hold": "held=1",
            "release": "held=0",
        }.get(action)
        if not change:
            raise ValueError("Invalid queue action")
        if action == "release":
            prior = db.execute("SELECT spec FROM jobs WHERE id=? AND status='queued'", (key,)).fetchone()
            if prior and json.loads(prior[0]).get("relay") in ("pending", "parked"):
                raise ValueError("This ticket is reserved by a placement")
            if prior and json.loads(prior[0]).get("relay") == "waiting":
                spec = json.loads(prior[0])
                spec["relay"] = "sent"
                db.execute("UPDATE jobs SET spec=? WHERE id=?", (json.dumps(spec), key))
        row = db.execute(
            "UPDATE jobs SET " + change + ", note='' WHERE id=? AND status='queued' AND kind='arena'",
            (key,),
        )
        if not row.rowcount:
            raise ValueError("Only queued Arena runs can be changed")


@contextmanager
def connect(home):
    db = sqlite3.connect(home / "queue.db", timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def settings(home, **values):
    with connect(home) as db:
        for key, value in values.items():
            db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, json.dumps(value)))
        return {
            "paused": False,
            "mode": "background",
            "reserve": 2.0,
            **{k: json.loads(v) for k, v in db.execute("SELECT * FROM settings")},
        }


def register(
    home,
    label,
    resources,
    *,
    csv=None,
    card=None,
    policy="adaptive",
    library=False,
    memory=None,
    transfer=False,
    steps=None,
    automatic=False,
    hourly_usd=None,
    defer=False,
    hold=False,
    effort="card",
):
    key = uuid.uuid4().hex[:12]
    folder = home / key
    if not label.strip() or len(label) > 96:
        raise ValueError("Supply a label of 1–96 characters")
    kind = "command" if csv is None else "arena"
    spec = dict(resources)
    if kind == "command" and (hold or effort != "card"):
        raise ValueError("Trainer settings belong to the custom command")
    if defer:
        if not automatic or kind != "arena":
            raise ValueError("Remote tickets require a registered auto project")
        spec["relay"] = "waiting"
    if hourly_usd is not None:
        if type(hourly_usd) not in (int, float) or not math.isfinite(hourly_usd) or hourly_usd < 0:
            raise ValueError("Use a finite nonnegative hourly rate per job")
        spec["hourly_usd"] = hourly_usd
    if automatic and (kind != "arena" or library or memory or transfer):
        raise ValueError("Use --auto with data and a card, without memory or library switches")
    if steps is not None:
        if kind != "command" or type(steps) is not int or steps <= 0:
            raise ValueError("Total steps must be a positive integer for a custom trainer")
        spec["steps"] = steps
    if kind == "arena":
        csv, card = Path(csv).resolve(strict=True), Path(card).resolve(strict=True)
        config = json.loads(card.read_bytes())
        if (
            policy not in ("adaptive", "strong", "uniform", "random")
            or not isinstance(config["contract"]["metric"], str)
            or not isinstance(config.get("domain"), str)
            or not budget.valid_limits(config.get("seconds"), config.get("trials"))
        ):
            raise ValueError("Check the offline policy and metric")
        if automatic:
            from ..auto.project import plan

            plan(config, policy=policy)
            spec["auto"] = True
        elif config["domain"] == "market":
            raise ValueError("Use --auto for a market card")
        if transfer and (not memory or policy not in ("adaptive", "uniform")):
            raise ValueError(
                "Experimental transfer needs a development ledger and adaptive or uniform policy"
            )
        spec.update(
            csv=str(csv), digest=fingerprint(csv), policy=policy, library=library, card=fingerprint(card)
        )
        set_depth(spec, config, effort)
        spec["input_bytes"] = csv.stat().st_size
        if memory:
            spec.update(history=fingerprint(memory), transfer=transfer)
        # A previous high-water mark can raise the request. Never reduce declared headroom.
        with connect(home) as db:
            prior = db.execute(
                "SELECT spec,peak,ended-started AS elapsed FROM jobs "
                "WHERE kind='arena' AND status='done' ORDER BY ended DESC LIMIT 100"
            ).fetchall()
        matches = [
            r
            for r in prior
            if all(
                json.loads(r["spec"]).get(k) == spec.get(k)
                for k in ("digest", "card", "policy", "library", "history", "transfer", "threads", "auto", "effort")
            )
        ]
        if matches:
            spec["ram"] = max(spec["ram"], math.ceil(max(r["peak"] for r in matches) * 125) / 100)
            spec["estimate"] = sorted(r["elapsed"] for r in matches)[len(matches) // 2]
    folder.mkdir(mode=0o700)
    if kind == "arena":
        (folder / "card.json").write_bytes(card.read_bytes())
        if memory:
            (folder / "development.jsonl").write_bytes(Path(memory).read_bytes())
    owner = psutil.Process()
    with connect(home) as db:
        db.execute(
            "INSERT INTO jobs(id,label,kind,status,created,owner,born,spec,held) VALUES(?,?,?,?,?,?,?,?,?)",
            (
                key,
                label,
                kind,
                "queued",
                time.time(),
                owner.pid,
                owner.create_time(),
                json.dumps(spec),
                int(defer or hold),
            ),
        )
    return key


def update(home, key, **values):
    with connect(home) as db:
        db.execute(
            "UPDATE jobs SET " + ",".join(f"{n}=?" for n in values) + " WHERE id=?",
            [*values.values(), key],
        )


def claim(home, host, target=None):
    """Serialize admission across workers, including independent foreground trainers."""
    with connect(home) as db:
        db.execute("BEGIN IMMEDIATE")
        policy = {k: json.loads(v) for k, v in db.execute("SELECT * FROM settings")}
        if policy.get("paused"):
            return None
        jobs = db.execute(
            "SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY priority DESC,created,id"
        ).fetchall()
        active = []
        for j in jobs:
            if j["status"] == "running" or j["kind"] == "command":
                if tree(j["owner"], j["born"]) is None:
                    if not j["pid"] or tree(j["pid"], j["child_born"]) is None:
                        db.execute(
                            "UPDATE jobs SET status='interrupted',note='Supervisor exited',ended=? WHERE id=?",
                            (time.time(), j["id"]),
                        )
                        continue
            if j["status"] == "running":
                active.append(dict(json.loads(j["spec"]), gpu=j["gpu"]))
        for j in jobs:
            if (
                j["held"]
                or j["status"] != "queued"
                or (j["id"] != target if target else j["kind"] != "arena")
            ):
                continue
            reason, gpu = admit(
                host,
                active,
                json.loads(j["spec"]),
                policy.get("mode", "background"),
                policy.get("reserve", 2.0),
            )
            if reason:
                if reason != j["note"]:
                    db.execute("UPDATE jobs SET note=? WHERE id=?", (reason, j["id"]))
                continue
            p = psutil.Process()
            db.execute(
                "UPDATE jobs SET status='running',started=?,gpu=?,note='',owner=?,born=? WHERE id=?",
                (time.time(), gpu, p.pid, p.create_time(), j["id"]),
            )
            return j["id"]
    return None


def read(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def detail(folder, automatic=False):
    """Project allowlisted numeric and recipe summaries only. Never return paths, raw rows or logs."""
    cfg = read(folder / "card.json")
    root = folder / "run"
    automatic = automatic or (root / "progress.json").exists()
    arena = root / "arena" if automatic else root
    profile = read(arena / "proposals.json").get("profile", {})
    data = read(arena / "decision.json")
    d = data.get("decision", {})
    audit = read(arena / "audit.json")
    result = dict(
        metric=cfg.get("contract", {}).get("metric"),
        domain=cfg.get("domain"),
        budget=cfg.get("seconds"),
        split=profile.get("split"),
        folds=profile.get("folds", {}),
        trials=cfg.get("trials"),
        search_rows=profile.get("search_rows"),
        menu=profile.get("menu", {}),
        stage="Screening" if profile else "Preparing",
    )
    if d:
        trials = [
            {
                "id": t["id"],
                "value": t["paired"]["candidate"],
                "parent": t["parent"],
                "gain": t["gain_vs_parent"],
                "seconds": t["seconds"],
                "branch": t["branch"],
                "stable": t["paired"]["stable"],
                "control": t["paired"]["control"],
                "different": t["different"],
            }
            for t in d["trials"]
        ]
        extra = d.get("effort", {})
        if extra.get("quality_trials"):
            result["quality"] = {k: extra[k] for k in ("status", "fold_fits", "extra_seconds", "accepted")}
            if extra.get("paired"):
                result["quality"]["gain"] = extra["paired"]["gain"]
        result.update(
            stage="Frozen",
            check=d["check"],
            choice=d["chosen"],
            selected=d["check_score"],
            starter=d["strong"],
            tests=trials,
            suggestions=insights.suggestions(result["metric"], result["split"], result["folds"], trials),
            layout=data["layout"],
            policy=d["policy"],
            elapsed=data["elapsed_seconds"],
            over=data["over_budget"],
        )
        if (
            audit
            and (not automatic or (root / "complete.json").exists())
            and audit.get("receipt") == fingerprint(arena / "decision.json")
        ):
            result.update(
                stage="Audited",
                audit={k: audit["scores"][k] for k in ("strong", "selected", "backup")},
                receipt=audit["receipt"],
                interval=audit["paired"]["strong"].get("ci95"),
            )
            result.update(insights.summarize(data, result, audit))
    if automatic:
        from .projects import inspect_run

        inspect_run(root, cfg, result)
    return result


def emit(step, metric, value, *, stage="Training"):
    """Custom trainers call this in their foreground process. Values are self-reported."""
    path = os.environ.get("RIGORML_METRICS")
    if not path:
        return
    if type(step) is not int or step < 0 or not math.isfinite(value) or not metric:
        raise ValueError("Expected a nonnegative step and a finite metric")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps([step, str(metric)[:48], float(value), str(stage)[:60]]) + "\n")


def points(folder):
    path = folder / "metrics.jsonl"
    if not path.is_file():
        return []
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 65536))
        rows = []
        for line in f:
            try:
                i, name, value, stage = json.loads(line)
                if (
                    type(i) is int
                    and i >= 0
                    and isinstance(name, str)
                    and isinstance(stage, str)
                    and isinstance(value, (int, float))
                    and math.isfinite(value)
                ):
                    rows.append([i, name[:48], value, stage[:60]])
            except (ValueError, TypeError, OverflowError):
                continue
        return rows[-200:]


def snapshot(home, host=None):
    with connect(home) as db:
        db.execute("BEGIN")
        now = time.time()
        ready = bool(db.execute("SELECT COUNT(*) FROM workers WHERE ts>?", (now - 12,)).fetchone()[0])
        cfg = {
            "paused": False,
            "mode": "background",
            "reserve": 2.0,
            **{k: json.loads(v) for k, v in db.execute("SELECT * FROM settings")},
        }
        jobs = db.execute(
            """SELECT * FROM jobs ORDER BY CASE status WHEN 'running' THEN 0
                      WHEN 'queued' THEN 1 ELSE 2 END,
                      CASE WHEN status='queued' THEN held END ASC,
                      CASE WHEN status='queued' THEN priority END DESC,
                      CASE WHEN status='queued' THEN created END ASC,
                      CASE WHEN status<>'queued' THEN COALESCE(ended,started,created) END DESC, id LIMIT 100"""
        ).fetchall()
        counts = dict(db.execute("SELECT status,count(*) FROM jobs GROUP BY status"))
    result = []
    for j in jobs:
        spec = json.loads(j["spec"])
        row = {
            k: j[k]
            for k in (
                "id",
                "label",
                "kind",
                "status",
                "created",
                "started",
                "ended",
                "note",
                "peak",
                "cpu",
            )
        }
        row["ask"] = {k: spec[k] for k in ("threads", "ram", "scratch", "vram")}
        row["estimate"] = spec.get("estimate")
        if psutil is not None and j["kind"] == "command":
            from .pilot import public

            estimates = public(home / j["id"] / "batch-plan.json")
            if estimates:
                row["batch_plan"] = estimates

        if "input_bytes" in spec:
            row["input_bytes"] = spec["input_bytes"]
        if "hourly_usd" in spec:
            row["hourly_usd"] = spec["hourly_usd"]
            if j["started"]:
                row["cost_usd"] = max(0, (j["ended"] or now) - j["started"]) * spec["hourly_usd"] / 3600
        row["held"] = bool(j["held"])
        row["policy"] = spec.get("policy")
        if spec.get("relay") in ("pending", "parked"):
            row["placement"] = spec["relay"]
        if "effort" in spec:
            row["effort"] = spec["effort"]
            row["modes"] = [] if spec.get("relay") else spec["modes"]
        if spec.get("auto") and read(home / j["id"] / "card.json").get("domain") == "market":
            row["policy"] = "fixed"
        row["_gpu"] = j["gpu"]
        if psutil is not None and j["status"] == "running" and j["pid"]:
            row["processes"] = tree(j["pid"], j["child_born"]) or []
        try:
            row["data"] = (
                detail(home / j["id"], spec.get("auto", False))
                if j["kind"] == "arena"
                else insights.custom(points(home / j["id"]), spec.get("steps"))
            )
            json.dumps(row["data"], allow_nan=False)
        except (ValueError, TypeError, KeyError, AttributeError, OSError):
            row["note"] = "Incomplete report"
            row["data"] = {}
        try:
            trace = json.loads(j["progress"])
            if "output_bytes" in trace:
                row["output_bytes"] = trace["output_bytes"]
            if trace.get("rss") and type(trace.get("width")) is int:
                row["memory"] = {
                    "seconds": trace["width"],
                    "points": [
                        [float(t), float(v)]
                        for t, v in trace["rss"][:120]
                        if math.isfinite(t) and math.isfinite(v)
                    ],
                }
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        result.append(row)
    schedule.plan(host, result, cfg, now, admit, ready)
    for j in result:
        j.pop("_gpu", None)
    return dict(
        jobs=result,
        counts=counts,
        settings=cfg,
        worker=ready,
        groups=insights.compare(result),
        summary=insights.distribution(result),
    )


def output_bytes(folder):
    """Size of regular files in Studio's run directory. Never follow links out of the run."""
    from stat import S_ISREG

    total = 0
    for base, dirs, files in os.walk(folder, followlinks=False):
        for name in files:
            try:
                info = (Path(base) / name).lstat()
            except OSError:
                continue
            if S_ISREG(info.st_mode):
                total += info.st_size
    return total


def execute(home, key, command=None):
    with connect(home) as db:
        j = db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
    spec = json.loads(j["spec"])
    folder = home / key
    env = dict(os.environ)
    env.update({k + "_NUM_THREADS": str(spec["threads"]) for k in ("OMP", "MKL", "OPENBLAS", "NUMEXPR")})
    env.update(CUDA_VISIBLE_DEVICES=j["gpu"] or "", RIGORML_METRICS=str(folder / "metrics.jsonl"))
    if j["kind"] == "command":
        env.update(RIGORML_VRAM_GIB=str(spec["vram"]), RIGORML_RAM_GIB=str(spec["ram"]), RIGORML_PILOT=str(folder / "batch-plan.json"))
    try:
        cwd = None
        if j["kind"] == "arena":
            if (
                fingerprint(spec["csv"]) != spec["digest"]
                or fingerprint(folder / "card.json") != spec["card"]
            ):
                raise ValueError("Inputs changed")
            cwd = ROOT
            command = [
                sys.executable,
                "-m",
                "rigorml",
                *(["auto"] if spec.get("auto") else ["lab", "arena"]),
                "run",
                str(folder / "run"),
                spec["csv"],
                str(folder / "card.json"),
                "--policy",
                spec["policy"],
            ]
            if "effort" in spec:
                depth = spec["effort"]
                command.extend(["--effort", depth["mode"], "--fit-workers", str(depth["workers"])])
            if spec["library"]:
                command.append("--library")
            if "history" in spec:
                ledger = folder / "development.jsonl"
                if fingerprint(ledger) != spec["history"]:
                    raise ValueError("Development ledger changed")
                command.extend(["--memory", str(ledger)])
                if spec["transfer"]:
                    command.append("--experimental-transfer")
        if not command:
            raise ValueError("Missing foreground command")
        with (folder / "output.log").open("xb") as log:
            proc = subprocess.Popen(
                command, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
            )
            peak = cpu = 0.0
            trace = insights.MemoryTrace()
            start = time.monotonic()
            try:
                born = psutil.Process(proc.pid).create_time()
                update(home, key, pid=proc.pid, child_born=born)
                while proc.poll() is None:
                    rows = tree(proc.pid, born) or []
                    if rows:
                        rss = sum(x["rss"] for x in rows)
                        trace.add(time.monotonic() - start, rss)
                        peak = max(peak, rss)
                        cpu = max(cpu, sum(x["cpu_seconds"] for x in rows))
                        update(home, key, peak=peak, cpu=cpu, progress=trace.dump())
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
            except psutil.NoSuchProcess:
                pass
            rc = proc.wait()
        saved = json.loads(trace.dump())
        saved["output_bytes"] = output_bytes(folder)
        update(home, key, progress=json.dumps(saved))
        if rc:
            update(home, key, status="failed", note=f"Exit {rc} · see local output.log", ended=time.time())
            return rc
        if j["kind"] == "arena" and (
            detail(folder, spec.get("auto", False))["stage"] != "Audited"
            or fingerprint(spec["csv"]) != spec["digest"]
        ):
            raise ValueError("Audit missing or data changed")
        update(home, key, status="done", ended=time.time())
        return 0
    except (ValueError, OSError, TypeError, KeyError) as exc:
        update(
            home,
            key,
            status="failed",
            note="Check input fingerprint" if isinstance(exc, ValueError) else type(exc).__name__,
            ended=time.time(),
        )
        return 1


def worker(home, stop, once=False):
    from concurrent.futures import ThreadPoolExecutor

    active = []
    worker_id = uuid.uuid4().hex
    try:
        return _consume(home, stop, once, worker_id, active, ThreadPoolExecutor)
    finally:
        with connect(home) as db:
            db.execute("DELETE FROM workers WHERE id=?", (worker_id,))


def _consume(home, stop, once, worker_id, active, pool_factory):
    with pool_factory(max_workers=4) as pool:
        while not stop.is_set():
            if not once:
                with connect(home) as db:
                    db.execute("DELETE FROM workers WHERE ts<?", (time.time() - 30,))
                    db.execute("INSERT OR REPLACE INTO workers VALUES (?,?)", (worker_id, time.time()))
            for task in list(active):
                if task.done():
                    task.result()
                    active.remove(task)
            key = claim(home, sample(home, first=True))
            if key:
                active.append(pool.submit(execute, home, key))
            if once:
                return active[-1].result() if active else 2
            stop.wait(1 if key else 2)
