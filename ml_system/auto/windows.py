"""Windows study ownership and lifetime of a single training stage.

The read handle doubles as stdin for private, non-interactive children.
A worker waits for the supervisor to put it in a kill-on-close Job before
loading any training code. Do not start a fit if assignment is denied.
"""

from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as w
import msvcrt
import os
import time


def api(name, result, *args):
    fn = getattr(c.WinDLL("kernel32", use_last_error=True), name)
    fn.argtypes = args
    fn.restype = result
    return fn


close = api("CloseHandle", w.BOOL, w.HANDLE)
create = api(
    "CreateFileW",
    w.HANDLE,
    w.LPCWSTR,
    w.DWORD,
    w.DWORD,
    w.LPVOID,
    w.DWORD,
    w.DWORD,
    w.HANDLE,
)


def claim(path, *, probe=False):
    # OPEN_EXISTING and full sharing for a viewer. The owner denies sharing
    # until all inherited copies close, including after a supervisor crash.
    handle = create(
        str(path), 0x80000000, 7 if probe else 0, None, 3 if probe else 4, 0x80, None
    )
    if handle == w.HANDLE(-1).value:
        err = c.get_last_error()
        if err == 32:  # ERROR_SHARING_VIOLATION
            raise BlockingIOError("Study in use")
        raise c.WinError(err)
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        close(handle)
        raise
    return os.fdopen(fd, "rb")


class Basic(c.Structure):
    _fields_ = [
        ("ProcessTime", c.c_longlong),
        ("JobTime", c.c_longlong),
        ("LimitFlags", w.DWORD),
        ("MinWorkingSet", c.c_size_t),
        ("MaxWorkingSet", c.c_size_t),
        ("ActiveProcessLimit", w.DWORD),
        ("Affinity", c.c_size_t),
        ("PriorityClass", w.DWORD),
        ("SchedulingClass", w.DWORD),
    ]


class Extended(c.Structure):
    _fields_ = [
        ("BasicLimitInformation", Basic),
        ("IoInfo", c.c_uint64 * 6),
        ("MemoryLimitsAndPeaks", c.c_size_t * 4),
    ]


@contextmanager
def stage_job(pid):
    """Own only the disposable worker and its descendants. Nested jobs require Windows 8+."""
    create_job = api("CreateJobObjectW", w.HANDLE, w.LPVOID, w.LPCWSTR)
    set_limit = api(
        "SetInformationJobObject", w.BOOL, w.HANDLE, c.c_int, w.LPVOID, w.DWORD
    )
    open_process = api("OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
    assign = api("AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)
    job = create_job(None, None)
    if not job:
        raise c.WinError(c.get_last_error())
    try:
        info = Extended()
        info.BasicLimitInformation.LimitFlags = (
            0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        if not set_limit(job, 9, c.byref(info), c.sizeof(info)):
            raise c.WinError(c.get_last_error())
        process = open_process(0x101, False, pid)  # SET_QUOTA | TERMINATE
        if not process:
            raise c.WinError(c.get_last_error())
        try:
            if not assign(job, process):
                raise c.WinError(c.get_last_error())
        finally:
            close(process)
        yield
    finally:
        close(job)


def wait_for_assignment(folder, deadline):
    gate = folder / ".assigned"
    limit = min(time.time() + 30, deadline)
    while time.time() < limit:
        try:
            gate.unlink()
            return
        except FileNotFoundError:
            time.sleep(0.025)
    raise TimeoutError("Stage did not enter its Windows job before the deadline")
