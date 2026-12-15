"""Evaluate a reviewed numerical recipe on a dedicated Linux worker.

Requires bubblewrap, a standalone Python 3.12 and a pinned venv. Only the
supplied arrays and selected runtime files enter the candidate's namespace.
Never run unknown downloads. This is data separation for a benchmark.
"""
import io
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np


CPU_LIMIT = 15
MEMORY = 3 * 1024**3
WALL_LIMIT = 25
OUTPUT = 128 * 1024

DRIVER = """
import sys, os, json, time, resource
sys.path.insert(0, '/packages')
import numpy as np
assert os.getcwd() == '/trial'
assert not any(os.path.exists(p) for p in ['/home','/Users','/root','/grader','/data'])
with np.load(sys.stdin.buffer, allow_pickle=False) as d:
    X, y, Q = d['X'], d['y'], d['Q']
    task, src = str(d['task']), str(d['src'])
ns = {}
exec(compile(src, 'recipe', 'exec'), ns)
values = np.asarray(ns['solve'](task, X, y, Q))
children = resource.getrusage(resource.RUSAGE_CHILDREN)
cpu = time.process_time() + children.ru_utime + children.ru_stime
print(json.dumps([cpu, values.tolist()], allow_nan=False))
"""


def run(task, inputs, source):
    """Call only after reviewing the recipe. No host-Python execution fallback."""
    runtime = Path(sys.base_prefix)
    packages = Path(sys.prefix) / "lib/python3.12/site-packages"
    if (sys.platform != "linux" or sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix
            or not packages.is_dir() or runtime in (Path("/"), Path("/usr"), Path.home())):
        raise RuntimeError("The study needs Linux, standalone CPython 3.12 and an isolated venv")
    payload = io.BytesIO()
    X, y, Q = inputs
    np.savez(payload, X=X, y=y, Q=Q, task=task, src=source)
    cmd = ["bwrap", "--unshare-all", "--as-pid-1", "--die-with-parent", "--new-session",
           "--ro-bind", "/usr/lib", "/usr/lib", "--symlink", "usr/lib", "/lib",
           "--symlink", "usr/lib", "/lib64", "--symlink", "lib", "/usr/lib64",
           "--ro-bind", str(runtime), "/runtime", "--ro-bind", str(packages), "/packages",
           "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/trial", "--chdir", "/trial",
           "--clearenv", "--setenv", "HOME", "/trial", "--setenv", "TMPDIR", "/trial",
           "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1",
           "--setenv", "MKL_NUM_THREADS", "1", "--setenv", "BLIS_NUM_THREADS", "1",
           "--setenv", "PYTHONHASHSEED", "0", "/runtime/bin/python3.12", "-sSB", "-c",
           "import io,sys; sys.stdin = io.TextIOWrapper(io.BytesIO(sys.stdin.buffer.read()))\n" + DRIVER]

    def limits():
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        for key, n in ((resource.RLIMIT_CPU, CPU_LIMIT), (resource.RLIMIT_AS, MEMORY),
                       (resource.RLIMIT_FSIZE, OUTPUT), (resource.RLIMIT_CORE, 0),
                       (resource.RLIMIT_NOFILE, 96)):
            resource.setrlimit(key, (n, n))

    def children():
        r = resource.getrusage(resource.RUSAGE_CHILDREN)
        return r.ru_utime + r.ru_stime

    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        started, before = time.monotonic(), children()
        try:
            rc = subprocess.run(cmd, input=payload.getvalue(), timeout=WALL_LIMIT,
                                stdout=out, stderr=err, preexec_fn=limits, check=False).returncode
        except subprocess.TimeoutExpired:
            rc = 124
        receipt = {"elapsed_s": round(time.monotonic()-started, 5), "cpu_s": round(children()-before, 5)}
        out.seek(0)
        if rc or receipt["cpu_s"] > CPU_LIMIT or receipt["elapsed_s"] > WALL_LIMIT:
            err.seek(0)
            print(err.read().decode(errors="replace")[-550:], file=sys.stderr)
            return dict(receipt, failure="runtime" if rc != 124 else "timeout")
        try:
            reported, values = json.load(out)
            if not np.isfinite(reported) or not 0 < reported <= CPU_LIMIT:
                return dict(receipt, failure="cpu")
            receipt["cpu_s"] = round(max(reported, receipt["cpu_s"]), 5)
            return dict(receipt, prediction=values)
        except (ValueError, TypeError, RecursionError):
            return dict(receipt, failure="invalid_output")
