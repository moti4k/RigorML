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

import psutil

from .probe import sample, tree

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


def admit(host, active, ask, mode, reserve):
    """Soft reservations. Allow for the entire outstanding request, even during startup."""
    cpu, ram, slots = MODES[mode]
    if len(active) >= slots:
        return "Worker slots occupied", None
    if sum(a["threads"] for a in active) + ask["threads"] > max(1, int(host["cores"] * cpu)):
        return "CPU thread budget", None
    if mode != "maximum" and host["cpu"] >= (85 if mode == "balanced" else 70):
        return "Host CPU busy", None
    used = sum(a["ram"] for a in active)
    if used + ask["ram"] > min(host["ram"] * ram, host["available"] - 0.5):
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
        db.execute("""CREATE TABLE IF NOT EXISTS jobs (
             id TEXT PRIMARY KEY, label TEXT, kind TEXT, status TEXT, created REAL, started REAL, ended REAL,
             owner INTEGER, born REAL, pid INTEGER, child_born REAL, note TEXT DEFAULT '',
             spec TEXT, gpu TEXT, peak REAL DEFAULT 0, cpu REAL DEFAULT 0, progress TEXT DEFAULT '{}')""")
        db.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)")
    return home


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
):
    key = uuid.uuid4().hex[:12]
    folder = home / key
    if not label.strip() or len(label) > 96:
        raise ValueError("Supply a label of 1–96 characters")
    kind = "command" if csv is None else "arena"
    spec = dict(resources)
    if kind == "arena":
        csv, card = Path(csv).resolve(strict=True), Path(card).resolve(strict=True)
        config = json.loads(card.read_bytes())
        if (
            policy not in ("adaptive", "strong", "uniform", "random")
            or not isinstance(config["contract"]["metric"], str)
            or not isinstance(config.get("domain"), str)
            or type(config.get("trials")) is not int
            or type(config.get("seconds")) not in (int, float)
            or not 0 < config["seconds"] <= 86400
        ):
            raise ValueError("Check the offline policy and metric")
        if transfer and (not memory or policy not in ("adaptive", "uniform")):
            raise ValueError(
                "Experimental transfer needs a development ledger and adaptive or uniform policy"
            )
        spec.update(
            csv=str(csv), digest=fingerprint(csv), policy=policy, library=library, card=fingerprint(card)
        )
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
                for k in ("digest", "card", "policy", "library", "history", "transfer", "threads")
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
            "INSERT INTO jobs(id,label,kind,status,created,owner,born,spec) VALUES(?,?,?,?,?,?,?,?)",
            (key, label, kind, "queued", time.time(), owner.pid, owner.create_time(), json.dumps(spec)),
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
            "SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY created"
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
            if j["status"] != "queued" or (j["id"] != target if target else j["kind"] != "arena"):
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


def detail(folder):
    """Project allowlisted numeric and recipe summaries only. Never return paths, raw rows or logs."""
    cfg = read(folder / "card.json")
    profile = read(folder / "run/proposals.json").get("profile", {})
    data = read(folder / "run/decision.json")
    d = data.get("decision", {})
    audit = read(folder / "run/audit.json")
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
            }
            for t in d["trials"]
        ]
        result.update(
            stage="Frozen",
            check=d["check"],
            choice=d["chosen"],
            selected=d["check_score"],
            starter=d["strong"],
            tests=trials,
            layout=data["layout"],
            policy=d["policy"],
            elapsed=data["elapsed_seconds"],
            over=data["over_budget"],
        )
        if audit and audit.get("receipt") == fingerprint(folder / "run/decision.json"):
            result.update(
                stage="Audited",
                audit={k: audit["scores"][k] for k in ("strong", "selected", "backup")},
                receipt=audit["receipt"],
                interval=audit["paired"]["strong"].get("ci95"),
            )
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
                    and isinstance(name, str)
                    and isinstance(stage, str)
                    and isinstance(value, (int, float))
                    and math.isfinite(value)
                ):
                    rows.append([i, name[:48], value, stage[:60]])
            except (ValueError, TypeError, OverflowError):
                continue
        return rows[-200:]


def snapshot(home):
    with connect(home) as db:
        jobs = db.execute("""SELECT * FROM jobs ORDER BY CASE status WHEN 'running' THEN 0
                      WHEN 'queued' THEN 1 ELSE 2 END, created DESC LIMIT 100""").fetchall()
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
        if j["status"] == "running" and j["pid"]:
            row["processes"] = tree(j["pid"], j["child_born"]) or []
        try:
            row["data"] = (
                detail(home / j["id"]) if j["kind"] == "arena" else {"points": points(home / j["id"])}
            )
            json.dumps(row["data"], allow_nan=False)
        except (ValueError, TypeError, KeyError, AttributeError, OSError):
            row["note"] = "Incomplete report"
            row["data"] = {}
        result.append(row)
    return dict(jobs=result, counts=counts, settings=settings(home))


def execute(home, key, command=None):
    with connect(home) as db:
        j = db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
    spec = json.loads(j["spec"])
    folder = home / key
    env = dict(os.environ)
    env.update({k + "_NUM_THREADS": str(spec["threads"]) for k in ("OMP", "MKL", "OPENBLAS", "NUMEXPR")})
    env.update(CUDA_VISIBLE_DEVICES=j["gpu"] or "", RIGORML_METRICS=str(folder / "metrics.jsonl"))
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
                "lab",
                "arena",
                "run",
                str(folder / "run"),
                spec["csv"],
                str(folder / "card.json"),
                "--policy",
                spec["policy"],
            ]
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
            try:
                born = psutil.Process(proc.pid).create_time()
                update(home, key, pid=proc.pid, child_born=born)
                while proc.poll() is None:
                    rows = tree(proc.pid, born) or []
                    peak = max(peak, sum(x["rss"] for x in rows))
                    cpu = max(cpu, sum(x["cpu_seconds"] for x in rows))
                    update(home, key, peak=peak, cpu=cpu)
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
            except psutil.NoSuchProcess:
                pass
            rc = proc.wait()
        if rc:
            update(
                home, key, status="failed", note=f"Exit {rc} · see local output.log", ended=time.time()
            )
            return rc
        if j["kind"] == "arena" and (
            detail(folder)["stage"] != "Audited" or fingerprint(spec["csv"]) != spec["digest"]
        ):
            raise ValueError("Audit missing or data changed")
        update(home, key, status="done", ended=time.time())
        return 0
    except (ValueError, OSError) as exc:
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
    with ThreadPoolExecutor(max_workers=4) as pool:
        while not stop.is_set():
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
