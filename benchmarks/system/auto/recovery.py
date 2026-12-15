"""Interrupt only a child launched here. Compare to an uninterrupted twelve-epoch fit."""

import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile

from examples.studio.recover import dataset, execute
from ml_system.studio import recovery


def compare(folder):
    _, cfg, files = dataset()
    full, broken = folder / "full", folder / "resumed"
    options = dict(
        steps=12, metric="log_loss", state_bytes=80_000, cache_bytes=1_000_000
    )
    first, second = [
        recovery.register(path, cfg, files, **options) for path in (full, broken)
    ]
    control = execute(full, first)
    child = [
        "from examples.studio.recover import execute",
        "import sys",
        "execute(sys.argv[1],sys.argv[2],pause=5)",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("RIGORML_")}
    with subprocess.Popen(
        [sys.executable, "-c", "\n".join(child), str(broken), second],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                if (
                    not selector.select(timeout=30)
                    or proc.stdout.readline().strip() != "partial 5"
                ):
                    raise RuntimeError("No confirmation of a partial fifth epoch")
        finally:
            proc.kill()
            proc.wait(timeout=10)
        status = proc.returncode
    with recovery.session(broken, second, cfg, files) as job:
        partial = job.summary()
        if partial["step"] != 4 or partial["scores"] != control["scores"][:4]:
            raise ValueError("Checkpoint does not match last committed step")
        job.clear_cache()
        cleared = job.summary()
        if cleared["cache_bytes"] or cleared["state_sha256"] != partial["state_sha256"]:
            raise ValueError("Invalid cache reset")
    actual = execute(broken, second)
    if actual != control or actual != execute(broken, second) or status >= 0:
        raise ValueError("Training restoration or finished-run replay failed")
    return dict(
        signal=-status,
        registration=second,
        partial=partial,
        bytes_after_clear=cleared["cache_bytes"],
        resumed=actual,
        continuous=control,
        repeat_noop=True,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(compare(Path(tmp)), indent=2, allow_nan=False))
