"""CLI-only handoff to a registered auto job on a trusted POSIX Studio worker."""

from hashlib import sha256
import json
import os
import tempfile
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from . import runtime
from .exchange import exchange
from ..auto.seal import encode, sha

FILES = ("complete.json", "choice.json", "report.md", "summary.json")


def identity(key, spec):
    if not spec.get("auto") or spec.get("relay") not in ("waiting", "sent", "pending", "parked"):
        raise ValueError("This job was not registered for handoff")
    return key + "." + sha256(encode({k: v for k, v in spec.items() if k not in ("relay", "routing")})).hexdigest()


def ticket(home, key):
    with runtime.connect(home) as db:
        row = db.execute("SELECT spec FROM jobs WHERE id=?", (key,)).fetchone()
    if not row:
        raise ValueError("Unknown job")
    return identity(key, json.loads(row[0]))


def respond(home, token, action):
    if not re.fullmatch(r"[a-f0-9]{12}\.[a-f0-9]{64}", token) or action not in (
        "status",
        "release",
        "collect",
    ):
        raise ValueError("Invalid request")
    key = token[:12]
    with runtime.connect(home) as db:
        db.execute("BEGIN IMMEDIATE" if action == "release" else "BEGIN")
        row = db.execute("SELECT * FROM jobs WHERE id=? AND kind='arena'", (key,)).fetchone()
        if not row:
            raise ValueError("Unknown remote job")
        spec = json.loads(row["spec"])
        if identity(key, spec) != token:
            raise ValueError("Unexpected job binding")
        held = bool(row["held"])
        if action == "release" and spec["relay"] in ("pending", "parked"):
            raise ValueError("This ticket is reserved by a placement")
        if action == "release" and spec["relay"] == "waiting":
            if row["status"] != "queued" or not held:
                raise ValueError("Unexpected handoff state")
            spec["relay"] = "sent"
            db.execute("UPDATE jobs SET held=0,spec=? WHERE id=?", (json.dumps(spec), key))
            held = False
        worker = bool(
            db.execute("SELECT COUNT(*) FROM workers WHERE ts>?", (time.time() - 12,)).fetchone()[0]
        )
        state = dict(
            ticket=token,
            status=row["status"],
            released=spec["relay"] == "sent",
            held=held,
            worker=worker,
            peak_gib=row["peak"],
            reason=row["note"],
        )
    if action == "collect":
        if state["status"] != "done":
            raise ValueError("Wait for a verified project")
        dest = home / key / "run"
        if any((dest / k).stat().st_size > 8 * 1024**2 for k in FILES):
            raise ValueError("Collect large reports locally")
        doc = {k: (dest / k).read_bytes().decode("utf-8") for k in FILES}
        verify(doc, spec)
        state["files"] = doc
    return state


def verify(doc, spec=None):
    if set(doc) != set(FILES):
        raise ValueError("Unexpected remote file set")
    stamp = json.loads(doc["complete.json"])
    for k, target in (
        ("choice.json", "receipt"),
        ("summary.json", "summary.json"),
        ("report.md", "report.md"),
    ):
        if sha256(doc[k].encode()).hexdigest() != stamp[target]:
            raise ValueError("Remote receipt mismatch")
    if json.loads(doc["summary.json"])["receipt"] != stamp["receipt"]:
        raise ValueError("Mismatched summary")
    choice = json.loads(doc["choice.json"])
    if spec and (choice["data"] != spec["digest"] or sha(spec["csv"]) != spec["digest"]):
        raise ValueError("Remote dataset changed")
    return stamp["receipt"]


def command(peer, checkout, python):
    if not re.fullmatch(r"[a-zA-Z0-9][\w.-]*(?:@[a-zA-Z0-9][\w.-]*)?", peer, re.ASCII):
        raise ValueError("Use a trusted SSH alias")
    for arg in (checkout, python):
        if not arg.startswith("/") or not arg.isprintable():
            raise ValueError("Use absolute paths on the remote machine")
    invocation = (
        "cd " + shlex.quote(checkout) + " && exec " + shlex.quote(python) + " -m ml_system.studio.relay"
    )
    return [
        "ssh",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=6",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ForwardAgent=no",
        "-T",
        peer,
        invocation,
    ]


def receive(response, token, action, folder):
    if response["ticket"] != token:
        raise ValueError("Wrong remote ticket")
    if action != "collect":
        if "files" in response:
            raise ValueError("Unexpected files")
        return response
    docs = response.pop("files")
    choice = verify(docs)
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (
        folder.is_symlink()
        or not folder.is_dir()
        or (os.name == "posix" and (folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o077))
    ):
        raise ValueError("Choose a private collection folder")
    for name in FILES:
        path = folder / name
        if path.is_symlink() or (path.exists() and path.read_bytes() != docs[name].encode()):
            raise ValueError("Another collection exists at this path")
    # Write the stamp last. An interrupted copy can be safely completed.
    for name in reversed(FILES):
        dest = folder / name
        if not dest.exists():
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as handle:
                tmp = Path(handle.name)
                handle.write(docs[name].encode())
            try:
                os.link(tmp, dest)
            except FileExistsError:
                if dest.is_symlink() or dest.read_bytes() != docs[name].encode():
                    raise ValueError("A different collection won a concurrent write")
            finally:
                tmp.unlink(missing_ok=True)
    return dict(**response, receipt=choice)


def bind(cmds):
    p = cmds.add_parser(
        "relay", help="Release or inspect one pre-registered job on an existing Studio worker over SSH"
    )
    p.add_argument("step", choices=("status", "release", "collect"))
    p.add_argument("ticket")
    for name in ("peer", "checkout", "python", "remote-home"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--output", type=Path)


def main(a):
    if (a.step == "collect") != (a.output is not None):
        raise ValueError("Use --output only when collecting")
    transfers = []
    response = request(a, a.step, transfers=transfers)
    result = receive(response, a.ticket, a.step, a.output)
    result["exchanges"] = transfers
    print(json.dumps(result, allow_nan=False))


def request(a, action, *, transfers=None, **extra):
    if not a.remote_home.startswith("/"):
        raise ValueError("Supply the absolute remote queue directory")
    payload = encode(dict(action=action, home=a.remote_home, ticket=a.ticket, **extra))
    try:
        reply, count = exchange(command(a.peer, a.checkout, a.python), payload, timeout=35)
    except subprocess.TimeoutExpired as e:
        raise ValueError("No confirmation. Request status for the same ticket.") from e
    except subprocess.CalledProcessError as e:
        raise ValueError(
            "Remote request failed. Check the same ticket and peer. "
            + (e.stderr or b"").decode(errors="replace")[-200:]
        ) from e
    message = json.loads(reply)
    if transfers is not None:
        transfers.append(dict(action=action, **count))
    return message


if __name__ == "__main__":
    try:
        r = json.loads(sys.stdin.buffer.read(8192))
        home = Path(r["home"])
        if not home.is_absolute() or not (home / "queue.db").is_file():
            raise ValueError("Existing Studio queue required")
        from . import route
        if r["action"] == "offer":
            answer = route.offer(runtime.dbdir(home), r["ticket"])
        elif r["action"] == "assign" and r["phase"] in ("launch", "park"):
            answer = route.commit(runtime.dbdir(home), r["ticket"], r["pair"], r["phase"])
        else:
            answer = respond(runtime.dbdir(home), r["ticket"], r["action"])
        print(json.dumps(answer, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError) as e:
        sys.exit(str(e))
