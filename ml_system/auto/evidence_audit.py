"""Read-only evidence review for a pinned project ledger. No file names in output."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
import re
import subprocess

from . import tracker
from .seal import sha


def _ancestry(commit):
    def git(*args):
        return subprocess.run(
            ["git", "--no-replace-objects", *args], capture_output=True, timeout=30
        )

    if not re.fullmatch(r"[a-f0-9]{40}", commit) or (
        git("cat-file", "-t", commit).stdout.strip() != b"commit"
    ):
        raise ValueError("Supply the full pinned Git commit in a local checkout")

    @lru_cache(maxsize=None)
    def check(version):
        if not version:
            return "missing"
        if not re.fullmatch(r"[a-f0-9]{7,40}", version):
            return "label"
        obj = git("rev-parse", "--verify", version + "^{commit}")
        if obj.returncode or not obj.stdout.decode().strip().startswith(version):
            return "unresolved"
        code = git("merge-base", "--is-ancestor", obj.stdout.decode().strip(), commit).returncode
        return {0: "ancestor", 1: "not_ancestor"}.get(code, "unresolved")

    return check


def audit(root, expected, *, history=False, commit=None, require_complete=False):
    """Recheck active evidence and optionally superseded bytes, once per path."""
    if not expected:
        raise ValueError("Supply an independent receipt with --expect or --head-file")
    events = []
    plan, receipt, length = tracker.replay(root, expected, events=events)
    check_version = _ancestry(commit) if commit is not None else None

    @lru_cache(maxsize=None)
    def fingerprint(name):
        try:
            path = Path(name)
            if path.is_file() and not path.is_symlink() and path.stat().st_size:
                return sha(path)
        except OSError:
            pass
        return None

    def valid(ref):
        return fingerprint(ref["path"]) == ref["sha256"]

    report = plan.report(valid)
    broken, reviews = [], []
    seen = set()
    for number, event in enumerate(events, 1):
        if "id" not in event:
            continue
        key = event["id"]
        current = plan.tasks[key]["last"] == number
        if not current and not history:
            continue
        for index, ref in enumerate(event["evidence"], 1):
            seen.add((ref["path"], ref["sha256"]))
            if not valid(ref):
                broken.append(dict(id=key, event=number, item=index, current=current))
    for key, row in plan.tasks.items():
        # A manual record may supersede a previous trial. Never carry the
        # previous trial's version over to the new evidence.
        event = events[row["last"] - 1] if row["last"] else {}
        version = event.get("trial", {}).get("version")
        kind = check_version(version) if check_version else ("recorded" if version else "missing")
        reviews.append(dict(id=key, event=row["last"], status=row["status"],
                            version=kind, files=len(row["evidence"])))
    passed = [r for r in reviews if r["status"] == "passed"]
    versions = Counter(r["version"] for r in passed)
    complete = len(passed) == len(reviews)
    ok = not broken and not report["counts"].get("stale") and (
        check_version is None or versions["ancestor"] == len(passed)
    ) and (complete or not require_complete)
    return dict(receipt=receipt, events=length, git_commit=commit, history=history,
                counts=report["counts"], versions_of_passed=dict(versions),
                distinct_references=len(seen), broken=broken, checks=reviews,
                complete=complete, ok=ok)
