"""One local controller and one trusted peer, both with pre-registered input."""

from hashlib import sha256
import json
from pathlib import Path

from ..auto.seal import encode, sha
from . import relay, runtime


def binding(spec):
    """The host and fold concurrency may differ. Data and search semantics must agree."""
    from ..arena.bundle import implementation
    from ..auto.project import implementation as project

    depth = dict(spec["effort"])
    depth.pop("workers")
    code = project()
    return sha256(encode(dict(
        card=spec["card"], data=spec["digest"], policy=spec["policy"], depth=depth,
        arena=implementation()["files"], runner=code["runner"], core=code["core"]["files"],
    ))).hexdigest()


def offer(home, token):
    """Return admission facts only. Never transfer rows, labels, or a command."""
    key = token[:12]
    state = relay.respond(home, token, "status")
    with runtime.connect(home) as db:
        spec = json.loads(db.execute("SELECT spec FROM jobs WHERE id=?", (key,)).fetchone()[0])
        busy = db.execute("SELECT spec, gpu FROM jobs WHERE status='running'").fetchall()
        queue = db.execute("SELECT count(*) FROM jobs WHERE status='queued' AND held=0").fetchone()[0]
    if spec["relay"] != "waiting" or not state["held"] or state["status"] != "queued":
        raise ValueError("Both jobs must be waiting for their first release")
    if sha(spec["csv"]) != spec["digest"] or sha(home / key / "card.json") != spec["card"]:
        raise ValueError("Modified input")
    cfg = runtime.settings(home)
    host = runtime.sample(home, first=True)
    active = [dict(json.loads(job["spec"]), gpu=job["gpu"]) for job in busy]
    reason, _ = runtime.admit(host, active, spec, cfg["mode"], cfg["reserve"])
    if not state["worker"] or cfg["paused"]:
        reason = "No active worker"
    return dict(ticket=token, binding=binding(spec), blocked=reason, queue=queue,
                workers=spec["effort"]["workers"], estimate=spec.get("estimate"))


def select(here, there):
    if here["binding"] != there["binding"]:
        raise ValueError("Data, task, implementation or search settings differ")
    live = {k: v for k, v in (("local", here), ("peer", there)) if not v["blocked"]}
    if not live:
        raise ValueError(f"No eligible worker · {here['blocked']} / {there['blocked']}")
    timed = all(r["estimate"] and r["estimate"] > 0 for r in live.values())

    def rank(key):
        row = live[key]
        return row["queue"], row["estimate"] if timed else -row["workers"], key == "local"

    return min(live, key=rank)


def commit(home, token, pair, phase):
    """Bind before releasing either ticket. Replays never reverse a hold or start a second fit."""
    import re
    if not isinstance(pair, str) or not re.fullmatch("[a-f0-9]{64}", pair) or phase not in (
        "local", "peer", "park", "launch", "confirmed"
    ):
        raise ValueError("Invalid route")
    key = token[:12]
    with runtime.connect(home) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
        if not row:
            raise ValueError("Unknown job")
        spec = json.loads(row["spec"])
        if relay.identity(key, spec) != token:
            raise ValueError("Ticket changed")
        saved = spec.get("routing")
        if saved:
            if saved["pair"] != pair or (phase != saved["phase"] and not (
                phase == "confirmed" and saved["phase"] == "local"
            )):
                raise ValueError("Already bound to a different placement")
            if phase != "confirmed" or spec["relay"] == "sent":
                return dict(ticket=token, pair=pair, phase=phase)
        elif phase == "confirmed" or spec["relay"] != "waiting":
            raise ValueError("Ticket already used or unbound")
        if row["status"] != "queued" or not row["held"]:
            raise ValueError("Ticket already active")
        if not saved:
            spec["routing"] = dict(pair=pair, phase=phase)
        release = phase in ("launch", "confirmed")
        spec["relay"] = "sent" if release else "pending" if phase == "local" else "parked"
        db.execute("UPDATE jobs SET held=?,spec=? WHERE id=?", (int(not release), json.dumps(spec), key))
        return dict(ticket=token, pair=pair, phase=phase)


def place(home, local, remote, destination, call):
    if local == remote:
        raise ValueError("Supply two distinct tickets")
    pair = sha256(encode([local, remote, destination])).hexdigest()
    if relay.ticket(home, local[:12]) != local:
        raise ValueError("Local ticket changed")
    with runtime.connect(home) as db:
        saved = json.loads(db.execute("SELECT spec FROM jobs WHERE id=?", (local[:12],)).fetchone()[0])
    if saved.get("routing"):
        selected = saved["routing"]["phase"]
        if selected not in ("peer", "local"):
            raise ValueError("Already used as the remote side")
    else:
        here, there = offer(home, local), call("offer")
        if there["ticket"] != remote:
            raise ValueError("Wrong remote offer")
        selected = select(here, there)
    commit(home, local, pair, selected)
    phase = "launch" if selected == "peer" else "park"
    reply = call("assign", pair=pair, phase=phase)
    if reply != dict(ticket=remote, pair=pair, phase=phase):
        raise ValueError("Unconfirmed placement. Retry the same pair.")
    if selected == "local":
        commit(home, local, pair, "confirmed")
    return dict(assigned=selected, ticket=local if selected == "local" else remote, pair=pair)


def bind(cmds):
    p = cmds.add_parser("route", help="Choose between two matching deferred jobs and release exactly one")
    p.add_argument("local_ticket")
    p.add_argument("ticket", help="Remote ticket")
    for option in ("peer", "checkout", "python", "remote-home"):
        p.add_argument("--" + option, required=True)


def main(args):
    transfers = []

    def call(action, **extra):
        return relay.request(args, action, transfers=transfers, **extra)

    peer = [args.peer, args.checkout, args.python, args.remote_home]
    result = place(runtime.dbdir(Path(args.home)), args.local_ticket, args.ticket, peer, call)
    print(json.dumps(dict(result, exchanges=transfers)))
