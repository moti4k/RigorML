"""An offline, append-only acceptance checklist. No code or commands from the plan are executed."""

from hashlib import sha256
import json
from pathlib import Path
import re

from .seal import encode, publish, save, sha


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def key(s):
    if not isinstance(s, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", s):
        raise ValueError("Use lowercase IDs with digits, dot, underscore or dash")
    return s


def title(s):
    if not isinstance(s, str) or not s.strip() or not s.isprintable():
        raise ValueError("Use nonempty single-line text")
    return s


def init(root, spec):
    if not isinstance(spec, list) or not spec:
        raise ValueError("Supply a list of acceptance checks")
    seen = set()
    for r in spec:
        if set(r) != {"id", "area", "check"} or key(r["id"]) in seen:
            raise ValueError("Provide unique checks with id, area and check")
        seen.add(r["id"])
        title(r["area"])
        title(r["check"])
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    (root / "events").mkdir()
    save(root / "checks.json", spec)
    start = digest(spec)
    save(root / "start.json", start)
    return status(root)


def apply(state, e):
    if e["id"] not in state or e["status"] not in ("open", "active", "passed", "blocked"):
        raise ValueError("Unknown ID or status")
    title(e["note"])
    if e["status"] == "passed" and not e["evidence"]:
        raise ValueError("Passing requires a real evidence file")
    state[e["id"]].update({k: e[k] for k in ("status", "note", "evidence")})


def read(root, expected=None):
    spec = json.loads((root / "checks.json").read_bytes())
    head = digest(spec)
    if json.loads((root / "start.json").read_bytes()) != head:
        raise ValueError("Acceptance list changed")
    state = {r["id"]: dict(**r, status="open", note="", evidence=[]) for r in spec}
    files = sorted((root / "events").glob("*.json"))
    for i, f in enumerate(files):
        v = json.loads(f.read_bytes())
        e = v["event"]
        if f.name != f"{i:06}.json" or e["parent"] != head or digest(e) != v["hash"]:
            raise ValueError("Changed or missing event")
        apply(state, e)
        head = v["hash"]
    if expected is not None and expected != head:
        raise ValueError("Stale or unexpected tracker receipt")
    return state, head, len(files)


def record(root, expected, task, status_name, note, files=()):
    state, head, i = read(root, expected)
    evidence = [dict(path=str(Path(f).resolve(strict=True)), sha256=sha(f)) for f in files]
    e = dict(parent=head, id=task, status=status_name, note=note, evidence=evidence)
    apply(state, e)
    # Exclusive publication also rejects two writers that read the same receipt.
    save(root / "events" / f"{i:06}.json", dict(event=e, hash=digest(e)))
    return status(root)


def status(root, expected=None):
    state, head, n = read(root, expected)
    counts = {}
    for task in state.values():
        for ev in task["evidence"]:
            try:
                good = sha(ev["path"]) == ev["sha256"]
            except OSError:
                good = False
            if not good:
                task["status"] = "stale"
                break
        counts[task["status"]] = counts.get(task["status"], 0) + 1
    queue = [r["id"] for s in ("stale", "active", "open") for r in state.values() if r["status"] == s]
    return dict(
        receipt=head,
        events=n,
        counts=counts,
        next=queue[:5],
        complete=counts.get("passed", 0) == len(state),
        checks=list(state.values()),
    )


def render(root, report):
    lines = [
        "# Progress",
        "",
        f"`{report['receipt']}`",
        "",
        " · ".join(f"{k} {v}" for k, v in sorted(report["counts"].items())),
        "",
        "Next · " + (", ".join(report["next"]) or ("complete" if report["complete"] else "blocked")),
    ]
    for area in dict.fromkeys(r["area"] for r in report["checks"]):
        lines.extend(["", "## " + area, ""])
        for r in report["checks"]:
            if r["area"] != area:
                continue
            mark = "x" if r["status"] == "passed" else " "
            lines.append(f"- [{mark}] **{r['id']}** {r['check']} · {r['status']}")
            if r["note"]:
                lines.append(f"  {r['note']}")
            for ev in r["evidence"]:
                lines.append(f"  Evidence · `{Path(ev['path']).name}` · `{ev['sha256'][:12]}`")
    publish(root / "PROGRESS.md", ("\n".join(lines) + "\n").encode())


def bind(cmds):
    t = cmds.add_parser("track", help="Keep a private acceptance checklist across sessions")
    s = t.add_subparsers(dest="step", required=True)
    for name in ("init", "record", "status"):
        p = s.add_parser(name)
        p.add_argument("root", type=Path)
        if name == "init":
            p.add_argument("checks", type=Path)
        else:
            p.add_argument("--expect", required=name == "record")
            if name == "record":
                p.add_argument("id")
                p.add_argument("state")
                p.add_argument("note")
                p.add_argument("--evidence", type=Path, nargs="+", default=[])
        p.add_argument("--full", action="store_true")


def main(a):
    if a.step == "init":
        result = init(a.root, json.loads(a.checks.read_bytes()))
    elif a.step == "record":
        result = record(a.root, a.expect, a.id, a.state, a.note, a.evidence)
    else:
        result = status(a.root, a.expect)
    render(a.root, result)
    if not a.full:
        del result["checks"]
    print(json.dumps(result, ensure_ascii=False))
