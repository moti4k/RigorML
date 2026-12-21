"""Loopback only. No path, SQL, remote target or program comes from the web client."""

from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import copy
from functools import lru_cache
import sys
import os
from pathlib import Path
import re
import secrets
import subprocess
import threading
import time
from urllib.parse import urlsplit

from . import probe, study, review, runtime
from .exchange import exchange
from .runtime import arrange, settings, snapshot, worker

HERE = Path(__file__).parent
FILES = {
    "/favicon.ico": ("studio.svg", "image/svg+xml"),
    "/relief": ("relief.html", "text/html"),
    "/relief.css": ("relief.css", "text/css"),
    "/optics.js": ("optics.js", "text/javascript"),
    "/relief.js": ("relief.js", "text/javascript"),
    "/": ("index.html", "text/html"),
    "/ui.css": ("ui.css", "text/css"),
    "/charts.js": ("charts.js", "text/javascript"),
    "/inspector.js": ("inspector.js", "text/javascript"),
    "/study.js": ("study.js", "text/javascript"),
    "/research.js": ("research.js", "text/javascript"),
    "/ui.js": ("ui.js", "text/javascript"),
}


@lru_cache(maxsize=1)
def catalogue_bytes():
    # Keep numerical dependencies out of the resident dashboard process.
    proc = subprocess.run(
        [sys.executable, "-m", "ml_system.studio.catalogue"],
        cwd=HERE.parents[1],
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"),
        capture_output=True,
        timeout=60,
        check=True,
    )
    return proc.stdout


def peer_sample(host):
    if not re.fullmatch(r"[a-zA-Z0-9][\w.-]*(?:@[a-zA-Z0-9][\w.-]*)?", host, re.ASCII):
        raise ValueError("Provide a trusted SSH alias or user@host")
    reply, transfer = exchange(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=4",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "ForwardAgent=no",
            "-T",
            host,
            "python3 -",
        ],
        Path(probe.__file__).read_bytes(),
        timeout=9,
    )
    data = json.loads(reply)
    data["exchange"] = transfer
    data["ts"] = time.time()
    return data


def monitor(history, collect, interval, stop):
    while not stop.is_set():
        try:
            s = collect()
            if history and not history[-1].get("offline"):
                prev = history[-1]
                for k in ("net", "disk_io"):
                    if k in s and k in prev:
                        s[k + "_mbps"] = [
                            round(max(0, (a - b) / max(0.01, s["ts"] - prev["ts"])) / 1e6, 2)
                            for a, b in zip(s[k], prev[k])
                        ]
            history.append(s)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            history.append(dict(ts=time.time(), offline=True))
        stop.wait(interval)


def plan_snapshot(root):
    """Read only the small private projection last published by the local tracker."""
    if root is None:
        return None
    try:
        path = root / "overview.json"
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1048576:
            raise ValueError
        data = json.loads(path.read_bytes())
        keep = (
            "revision",
            "events",
            "reason",
            "minutes",
            "remaining_minutes",
            "verified_at",
            "receipt",
            "waiting",
            "reframe",
            "focus",
            "test",
        )
        panel = {k: data[k] for k in keep}
        if (
            any(type(v) not in (str, int, type(None)) for v in panel.values())
            or type(panel["events"]) is not int
            or len(list((root / "events").glob("*.json"))) != panel["events"]
            or not isinstance(data["tasks"], list)
            or not data["tasks"]
        ):
            raise ValueError
        for field, names in [
            ("tasks", ("id", "area", "status", "check", "attempts", "minutes", "needs", "reframe")),
            ("recent", ("event", "revision", "id", "minutes", "outcome")),
        ]:
            panel[field] = [{k: row[k] for k in names} for row in data[field]]
            for row in panel[field]:
                for k, v in row.items():
                    if k == "needs":
                        if not isinstance(v, list) or not all(isinstance(s, str) for s in v):
                            raise ValueError
                    elif type(v) not in (str, int, bool, type(None)):
                        raise ValueError
        return panel
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return {"error": True}


class StudioServer(ThreadingHTTPServer):
    # A cold browser can request the stylesheet and five scripts together.
    # Leave room for speculative connections and the first state poll.
    request_queue_size = 32


def make_server(home, port, hosts, manage, plan=None, experiment=None, card=None, panel=None, history=None,
                *, project=None):
    if project and manage:
        raise ValueError("Project viewers are read only")
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, data, kind="application/json", status=200):
            body = data if isinstance(data, bytes) else json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; "
                "object-src 'none'; base-uri 'none'; form-action 'none'",
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            try:
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def allowed(self):
            return self.headers.get("Host") in (
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            ) and self.headers.get("Sec-Fetch-Site", "none") in ("same-origin", "none")

        def do_GET(self):
            if not self.allowed():
                return self.send({}, status=403)
            route = urlsplit(self.path).path
            if route in FILES:
                name, kind = FILES[route]
                return self.send((HERE / name).read_bytes(), kind)
            if project and route == "/api/session":
                return self.send(project.ident)
            if route == "/api/state":
                streams = {k: list(v.copy()) for k, v in hosts.items()}
                local = streams.get("Local")
                refs, feed = project.read() if project else ({}, None)
                state = snapshot(refs.get("queue", home), local[-1] if local else None)
                active = study.snapshot(refs.get("study", experiment), card, refs.get("panel", panel))
                if project:
                    state["session"] = feed
                    state["session"]["needs_psutil"] = sys.platform != "linux" and runtime.psutil is None
                public = copy.deepcopy(streams)
                for stream in public.values():
                    for sample in stream:
                        for gpu in sample.get("gpus", []):
                            gpu.pop("uuid", None)
                return self.send(
                    dict(
                        **state,
                        hosts=public,
                        plan=plan_snapshot(refs.get("plan", plan)),
                        study=active,
                        history=review.snapshot(refs.get("review", history), active),
                        now=time.time(),
                        control=token if manage else None,
                    )
                )
            if route == "/api/catalogue":
                try:
                    return self.send(catalogue_bytes())
                except (OSError, subprocess.SubprocessError):
                    return self.send({}, status=503)
            if route == "/api/example":
                from benchmarks.system.studio.preview import recording

                return self.send(recording())
            if route == "/api/library":
                from ..methods import cards

                return self.send(cards())
            if route == "/api/studies":
                from benchmarks.system.studio.preview import studies

                return self.send(studies())
            self.send({}, status=404)

        def do_POST(self):
            if (
                not self.allowed()
                or not manage
                or self.headers.get("Origin") != "http://" + self.headers["Host"]
                or not secrets.compare_digest(self.headers.get("X-Studio-Token", ""), token)
            ):
                return self.send({}, status=403)
            match = re.fullmatch(r"/api/queue/([a-f0-9]{12})/(first|hold|release|fast|card|quality)", self.path)
            if match:
                try:
                    arrange(home, *match.groups())
                except ValueError:
                    return self.send({}, status=409)
                return self.send({"ok": True})
            if self.path not in ("/api/pause", "/api/resume"):
                return self.send({}, status=404)
            self.send(settings(home, paused=self.path == "/api/pause"))

    return StudioServer(("127.0.0.1", port), Handler)


def serve(home, port, peers, manage, plan=None, experiment=None, card=None, panel=None, history=None):
    stop = threading.Event()
    histories = {"Local": deque(maxlen=240)}
    jobs = [(monitor, (histories["Local"], lambda: probe.sample(home, first=True), 3, stop))]
    for n, peer in enumerate(peers, 1):
        remote = histories[f"SSH {n}"] = deque(maxlen=40)
        jobs.append((monitor, (remote, lambda h=peer: peer_sample(h), 20, stop)))
    if manage:
        jobs.append((worker, (home, stop)))
    with make_server(home, port, histories, manage, plan, experiment, card, panel, history) as httpd:
        threads = [threading.Thread(target=f, args=a, daemon=f != worker) for f, a in jobs]
        for t in threads:
            t.start()
        print(f"RigorML Studio · http://127.0.0.1:{httpd.server_port}/", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            if manage:
                threads[-1].join()
