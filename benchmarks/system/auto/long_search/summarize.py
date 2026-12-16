"""Publish aggregate measurements only. Never copy a job directory into a report."""

from pathlib import Path
import json
import sys
import statistics
from ml_system.auto.seal import sha, load


def read(path):
    return json.loads(path.read_text())


def report(home):
    arms = {}
    for arm in ("old", "new"):
        path = home / arm
        frozen = read(path / "frozen.json")
        audit = read(path / "audit.json")
        rows = {}
        for name, r in frozen.items():
            decision = load(path / name / "choice.json", r["receipt"])
            detail = load(path / name / "arena/decision.json", decision["arena"])[
                "decision"
            ]
            extra = r["exploration"].get("records", [])
            distinct = {k["oof"] for k in extra if k["status"] == "measured"}
            assert len(distinct) == len(extra)
            if arm == "new":
                assert r["data"] == arms["old"]["tasks"][name]["data"]
            rows[name] = dict(
                data=r["data"],
                selected=r["selected"],
                check=r["check"],
                extra=len(extra),
                fits=r["fits"],
                freeze_seconds=r["seconds"],
                extra_seconds=sum(k["seconds"] for k in extra),
                ensemble_gain=detail["effort"]["paired"]["gain"],
                held=audit[name],
            )
        arms[arm] = dict(freeze=sha(path / "frozen.json"), tasks=rows)
    delta = [
        arms["old"]["tasks"][k]["held"]["score"] - v["held"]["score"]
        for k, v in arms["new"]["tasks"].items()
    ]
    rows = {}
    locked = read(home / "shift" / "locked.json")
    for seed, root in [("532", home / "test1" / "week")] + [
        (k, home / "shift" / k / "study") for k in locked
    ]:
        s = read(root / "status.json")
        key = s["native"]["receipt"]
        if seed in locked:
            assert key == locked[seed]
        choice = load(root / "native" / "choice.json", key)
        r = read(root / "native" / "audit.json")
        assert key == r["receipt"] == s["final"]["receipt"]
        assert s["final"]["score"] == r["scores"][choice["selected"]]
        rows[seed] = dict(
            receipt=key,
            method=s["decision"]["selected"],
            held=r["scores"],
            chosen=r["selected"],
            check=choice["check"],
            primary=r["comparisons"][0],
            elapsed=s["ended"] - read(root / "request.json")["started"],
            review=s["review_ended"] - s["review_started"],
        )
    follow = [rows[k] for k in locked]
    means = {
        k: statistics.mean(
            row["held"][row["chosen"] if k == "chosen" else k] for row in follow
        )
        for k in ("incumbent", "pixel", "shift", "chosen")
    }
    return dict(
        search=arms,
        ties=sum(abs(v) <= 1e-8 for v in delta),
        native=rows,
        followup_means=means,
    )


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
