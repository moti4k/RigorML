"""Host telemetry. The Linux fallback can run over SSH without installing RigorML."""

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

GIB = 1024**3


def gpus():
    try:
        columns = "index,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + columns, "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            timeout=2,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    def num(value, scale=1):
        try:
            return round(float(value) / scale, 2)
        except ValueError:
            return None

    cards = []
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    for line in result.stdout.splitlines():
        p = [s.strip() for s in line.split(",")]
        if len(p) == 8 and p[0].isdigit():
            if visibility is not None and not {p[0], p[1]}.intersection(
                visibility.split(",")
            ):
                continue
            cards.append(
                dict(
                    index=int(p[0]),
                    uuid=p[1],
                    name=p[2],
                    used=num(p[3], 1024),
                    total=num(p[4], 1024),
                    busy=num(p[5]),
                    temp=num(p[6]),
                    watts=num(p[7]),
                )
            )
    return cards


def cpu_sensors(root=Path("/sys/class/hwmon")):
    """Summarize recognized CPU chips. Never treat Tctl as a die measurement."""
    peaks = {}

    def read(path):
        try:
            return path.read_text().strip()
        except (OSError, UnicodeError):
            return ""

    def record(path, key, scale, low, high):
        try:
            value = int(read(path)) / scale
        except (ValueError, OverflowError):
            return
        if low <= value <= high:
            peaks[key] = max(peaks.get(key, low), round(value, 2))

    try:
        for hw in root.glob("hwmon*"):
            driver = read(hw / "name")
            if driver not in {"coretemp", "k10temp", "zenpower"}:
                continue
            for path in hw.glob("temp*_input"):
                label = read(hw / path.name.replace("_input", "_label"))
                if driver == "coretemp":
                    key = (
                        "package"
                        if label.startswith("Package id ")
                        else "core"
                        if label.startswith("Core ")
                        else None
                    )
                else:
                    key = (
                        "ccd"
                        if label.startswith("Tccd")
                        else {"Tctl": "control", "Tdie": "die"}.get(label)
                    )
                if key:
                    record(path, key, 1000, -50, 180)
            for path in hw.glob("power*_input"):
                label = read(hw / path.name.replace("_input", "_label")).lower()
                if label in {"package", "cpu package"}:
                    record(path, "package_watts", 1_000_000, 0, 10000)
    except OSError:
        pass
    return peaks


def linux_net(path=Path("/proc/net/dev")):
    """All interfaces, like the aggregate psutil counter. Includes virtual devices."""
    try:
        fields = [
            line.rsplit(":", 1)[1].split()
            for line in path.read_text().splitlines()
            if ":" in line
        ]
        if fields:
            return [sum(int(v[i]) for v in fields) for i in (0, 8)]
    except (OSError, ValueError, IndexError):
        pass
    return None


def linux():
    def ticks():
        rows = [
            list(map(int, line.split()[1:9]))
            for line in Path("/proc/stat").read_text().splitlines()
            if line.startswith("cpu")
        ]
        return [(sum(v), sum(v[3:5])) for v in rows]

    start = ticks()
    ram = {
        s.split(":")[0]: int(s.split()[1]) / 1024**2 for s in Path("/proc/meminfo").read_text().splitlines()
    }
    time.sleep(0.12)
    end = ticks()
    load = [
        round(100 * (1 - (d - b) / (c - a)), 1) if c > a and 0 <= d - b <= c - a else None
        for (a, b), (c, d) in zip(start, end)
    ]
    return dict(
        cpu=load[0],
        per_cpu=load[1:] if len(start) == len(end) else [],
        available=ram["MemAvailable"],
        ram=ram["MemTotal"],
        swap=ram["SwapTotal"] - ram["SwapFree"],
    )


def sample(path, *, first=False):
    try:
        import psutil
    except ImportError:
        info = linux()
        counters = linux_net()
        if counters:
            info["net"] = counters
    else:
        if first:
            psutil.cpu_percent(percpu=True)
        ram = psutil.virtual_memory()
        # Windows can disable page-file counters independently of memory data.
        try:
            swap = psutil.swap_memory().used / GIB
        except (OSError, RuntimeError, NotImplementedError):
            swap = None
        info = dict(
            cpu=psutil.cpu_percent(0.1 if first else None),
            per_cpu=psutil.cpu_percent(percpu=True),
            available=ram.available / GIB,
            ram=ram.total / GIB,
            swap=swap,
        )
        for key, source, attrs in (
            ("disk_io", psutil.disk_io_counters, ["read_bytes", "write_bytes"]),
            ("net", psutil.net_io_counters, ["bytes_recv", "bytes_sent"]),
        ):
            try:
                data = source()
                if data:
                    info[key] = [getattr(data, a) for a in attrs]
            except (OSError, RuntimeError, NotImplementedError):
                pass
    if platform.system() == "Linux":
        info["cpu_sensors"] = cpu_sensors()
    disk = shutil.disk_usage(path)
    return dict(
        info,
        os=platform.system(),
        arch=platform.machine(),
        cores=os.cpu_count() or 1,
        disk=disk.total / GIB,
        free=disk.free / GIB,
        gpus=gpus(),
        ts=time.time(),
    )


def tree(pid, born):
    import psutil

    rows = []
    try:
        proc = psutil.Process(pid)
        if abs(proc.create_time() - born) > 0.01:
            return None
        for child in [proc, *proc.children(recursive=True)]:
            try:
                with child.oneshot():
                    times = child.cpu_times()
                    rows.append(
                        dict(
                            pid=child.pid,
                            rss=child.memory_info().rss / GIB,
                            cpu_seconds=times.user + times.system,
                        )
                    )
            except psutil.Error:
                continue
    except psutil.NoSuchProcess:
        return None
    except psutil.Error:
        return []
    return rows


if __name__ == "__main__":
    print(json.dumps(sample(Path.home(), first=True), allow_nan=False))
