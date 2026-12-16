"""Append-only project history with private artifacts and an optional read-only Studio summary."""

from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time

from .seal import encode, publish, save, sha
from .sequence import Plan


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def init(root, spec):
    Plan(spec)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    (root / "events").mkdir()
    save(root / "checks.json", spec)
    save(root / "start.json", digest(spec))
    return status(root)


def replay(root, expected=None, *, events=None):
    spec = json.loads((root / "checks.json").read_bytes())
    head = digest(spec)
    if json.loads((root / "start.json").read_bytes()) != head:
        raise ValueError("Acceptance list changed")
    plan = Plan(spec)
    files = sorted((root / "events").glob("*.json"))
    for i, f in enumerate(files):
        v = json.loads(f.read_bytes())
        e = v["event"]
        if f.name != f"{i:06}.json" or e["parent"] != head or digest(e) != v["hash"]:
            raise ValueError("Changed or missing event")
        plan.apply(e, i + 1)
        if events is not None:
            events.append(e)
        head = v["hash"]
    if expected is not None and expected != head:
        raise ValueError("Stale or unexpected tracker receipt")
    return plan, head, len(files)


def read(root, expected=None):
    plan, head, length = replay(root, expected)
    return plan.tasks, head, length


def good(ev):
    try:
        return Path(ev["path"]).is_file() and sha(ev["path"]) == ev["sha256"]
    except OSError:
        return False


def append(root, expected, event):
    if not expected:
        raise ValueError("Save the previous receipt separately")
    plan, head, n = replay(root, expected)
    if event.get("status") == "passed" and event["id"] in plan.report(good)["waiting"]:
        raise ValueError("Pass the prerequisites first")
    event.update(parent=head)
    plan.apply(event, n + 1)
    receipt = digest(event)
    # A partial write is never an event. Hard linking also rejects two writers at the same head.
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            f.write(encode(dict(event=event, hash=receipt)))
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, root / "events" / f"{n:06}.json")
    finally:
        tmp.unlink(missing_ok=True)
    return status(root, receipt)


def record(root, expected, task, status_name, note, files=(), *, trial=None):
    evidence = []
    for f in files:
        p = Path(f).resolve(strict=True)
        if not p.is_file() or not p.stat().st_size:
            raise ValueError("Supply a nonempty evidence file")
        evidence.append(dict(path=str(p), sha256=sha(p)))
    event = dict(id=task, status=status_name, note=note, evidence=evidence)
    if trial is not None:
        event["trial"] = trial
    return append(root, expected, event)


def attempt(root, expected, task, outcome, note, *, version, minutes, next_test="", files=()):
    state = outcome if outcome in ("blocked", "passed") else "active"
    trial = dict(version=version, minutes=minutes, outcome=outcome, next_test=next_test)
    return record(root, expected, task, state, note, files, trial=trial)


def revise(root, expected, changes, note):
    return append(root, expected, dict(patch=changes, note=note))


def status(root, expected=None):
    plan, head, n = replay(root, expected)
    return dict(receipt=head, events=n, **plan.report(good))


def snapshot(report):
    """Only these fields may be displayed in Studio. Exclude notes, local paths and run versions."""
    panel = {
        k: report[k] for k in ("revision", "events", "counts", "reason", "minutes", "remaining_minutes")
    }
    decision = report["handoff"]
    panel.update(
        verified_at=int(time.time()),
        receipt=report["receipt"][:12],
        waiting=len(report["waiting"]),
        reframe=len(report["reframe"]),
        tasks=[
            dict(
                **{k: t[k] for k in ("id", "area", "status", "check", "attempts", "minutes")},
                needs=report["waiting"].get(t["id"], []),
                reframe=t["id"] in report["reframe"],
            )
            for t in report["checks"]
        ],
        recent=[
            dict(
                event=h["event"],
                revision=h["revision"],
                id=h.get("id"),
                minutes=h.get("minutes", 0),
                outcome=h.get("outcome", "revise"),
            )
            for h in report["history"][-8:][::-1]
        ],
        focus=decision["id"] if decision else None,
        test=decision["test"] if decision else None,
    )
    return panel


def render(root, report):
    lines = [
        "# Progress",
        "",
        f"`{report['receipt']}`",
        "",
        f"Plan v{report['revision']} · {report['events']} events · {report['minutes']} recorded minutes",
        " · ".join(f"{k} {v}" for k, v in sorted(report["counts"].items())),
        "",
        "Next · " + (", ".join(report["next"]) or report["reason"]),
    ]
    if report.get("context"):
        ctx = report["context"]
        lines += ["", f"{ctx['topic']} · {ctx['mode']} · {ctx['domain']} · {ctx['data']}"]
    if report["handoff"]:
        lines += ["", f"**{report['reason']}** · {report['handoff']['test']}"]
    if report["remaining_minutes"] is not None:
        lines += ["", f"Minutes left · {report['remaining_minutes']}"]
    if report["reframe"]:
        lines += ["", "Change the experiment or revisit its premise · " + ", ".join(report["reframe"])]
    for area in dict.fromkeys(r["area"] for r in report["checks"]):
        lines.extend(["", "## " + area, ""])
        for r in report["checks"]:
            if r["area"] != area:
                continue
            mark = "x" if r["status"] == "passed" else " "
            lines.append(f"- [{mark}] **{r['id']}** {r['check']} · {r['status']}")
            if r["id"] in report["waiting"]:
                lines.append("  Waiting for " + ", ".join(report["waiting"][r["id"]]))
            if r["note"]:
                lines.append(f"  {r['note']}")
            if r["attempts"]:
                lines.append(f"  {r['attempts']} trials · {r['minutes']} min · {r['version']}")
            for ev in r["evidence"]:
                lines.append(f"  Evidence · `{Path(ev['path']).name}` · `{ev['sha256'][:12]}`")
    publish(root / "PROGRESS.md", ("\n".join(lines) + "\n").encode())
    publish(root / "overview.json", encode(snapshot(report)))


def bind(cmds):
    t = cmds.add_parser("track", help="Resume a private project across sessions")
    s = t.add_subparsers(dest="step", required=True)
    for name in ("init", "record", "status", "revise", "attempt", "next", "audit"):
        p = s.add_parser(name)
        p.add_argument("root", type=Path)
        p.add_argument(
            "--head-file",
            type=Path,
            help="Check a separate receipt file and advance it after a successful change",
        )
        if name == "init":
            p.add_argument("checks", type=Path)
        else:
            p.add_argument("--expect", required=name not in ("status", "next", "audit"))
            if name == "revise":
                p.add_argument("patch", type=Path)
                p.add_argument("note")
            if name in ("record", "attempt"):
                p.add_argument("id")
                p.add_argument("state")
                p.add_argument("note")
                p.add_argument("--evidence", type=Path, nargs="+", default=[])
                if name == "attempt":
                    p.add_argument("--minutes", type=int, required=True)
                    p.add_argument("--version", required=True)
                    p.add_argument("--next-test", default="")
        if name == "audit":
            p.add_argument("--history", action="store_true", help="Check superseded evidence too")
            p.add_argument("--commit", help="Require a Git ancestor for each passed decision")
            p.add_argument("--require-complete", action="store_true", help="Fail for unfinished work")
        else:
            p.add_argument("--full", action="store_true")


def head_check(root, path, expected, *, create=False):
    if path is None:
        return expected
    if path.is_symlink() or path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Keep the receipt outside the tracker in a regular file")
    if create:
        if path.exists() or not path.parent.is_dir():
            raise ValueError("Provide a new receipt path in an existing directory")
        return None
    if not path.is_file() or path.stat().st_size > 66:
        raise ValueError("Expected a separate tracker receipt")
    stored = path.read_text(encoding="ascii").strip()
    if not stored or expected is not None and expected != stored:
        raise ValueError("Stale receipt file")
    return stored


def checkpoint(root, report, path=None, expected=None):
    if path is not None:
        data = (report["receipt"] + "\n").encode()
        if expected is None:
            with path.open("xb") as f:
                f.write(data)
        elif report["receipt"] != expected:
            head_check(root, path, expected)
            publish(path, data)
    render(root, report)


def main(a):
    expected = head_check(a.root, a.head_file, getattr(a, "expect", None), create=a.step == "init")
    if a.step == "audit":
        from .evidence_audit import audit

        result = audit(a.root, expected, history=a.history, commit=a.commit,
                       require_complete=a.require_complete)
        print(json.dumps(result))
        if not result["ok"]:
            raise SystemExit(1)
        return
    if a.step == "next" and not expected:
        raise ValueError("Provide --expect or --head-file to resume")
    if a.step == "init":
        result = init(a.root, json.loads(a.checks.read_bytes()))
    elif a.step == "record":
        result = record(a.root, a.expect, a.id, a.state, a.note, a.evidence)
    elif a.step == "revise":
        result = revise(a.root, a.expect, json.loads(a.patch.read_bytes()), a.note)
    elif a.step == "attempt":
        result = attempt(
            a.root,
            a.expect,
            a.id,
            a.state,
            a.note,
            files=a.evidence,
            version=a.version,
            minutes=a.minutes,
            next_test=a.next_test,
        )
    else:
        result = status(a.root, expected)
    checkpoint(a.root, result, a.head_file, expected)
    if not a.full:
        del result["checks"], result["history"]
        if a.step == "next":
            result["waiting"] = len(result["waiting"])
            result["reframe"] = result["reframe"][:5]
    print(json.dumps(result, ensure_ascii=False))
