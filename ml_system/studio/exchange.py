"""Measure controller-side data for one successful SSH exchange."""

import subprocess
import time


def exchange(command, payload, timeout):
    start = time.monotonic()
    proc = subprocess.run(command, input=payload, capture_output=True, timeout=timeout, check=True)
    return proc.stdout, dict(
        sent_bytes=len(payload),
        received_bytes=len(proc.stdout),
        elapsed_ms=round((time.monotonic() - start) * 1000, 2),
    )
