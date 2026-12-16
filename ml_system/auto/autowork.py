"""One disposable, single-threaded stage of an unattended local study."""

import os
from pathlib import Path
import shutil
import sys
import threading
import time

from .autopilot import action, check, read
from .seal import load, save, sha


def depth(job, card, evidence, remaining, control_seconds):
    from ..arena.budget import options

    if job["effort"] != "auto":
        return job["effort"], "User choice"
    if "quality" not in options(card, "adaptive"):
        return "card", "Task or trial cap excludes the additional ensemble"
    if card["domain"] == "market":
        return (
            "quality",
            "Compare training histories inside each rule on the earlier sessions",
        )
    if remaining < 4 * control_seconds:
        return "card", "Limited time relative to the measured starter cost"
    if card["trials"] >= 6 + bool(card.get("specialist")):
        return (
            "quality",
            "Room for all three discovery branches and an inner-fold ensemble",
        )
    if evidence.get("fold_disagreement") and card["trials"] >= 4 + bool(
        card.get("specialist")
    ):
        return (
            "quality",
            "No common winner across inner folds. Test a mixture and an error-driven alternative",
        )
    return "card", "Prefer coverage of distinct mechanisms on a small trial budget"


def investigate(root, s, card):
    from . import project

    evidence = {}
    if "control" in s["completed"]:
        base = root / s["completed"]["control"]["directory"] / "run"
        folder = base / "arena"
        profile = read(folder / "proposals.json")["profile"]
        from ..arena.workflow import search_library

        evidence["diagnostics"] = profile
        evidence["related"] = search_library(
            dict(packet=profile, family=card["family"]), card.get("exclude", [])
        )
        best = max if profile["metric"] in ("accuracy", "ndcg10") else min
        folds = list(profile["folds"].values())
        winners = set(range(len(folds)))
        for fold in zip(*folds, strict=True):
            winners &= {i for i, score in enumerate(fold) if score == best(fold)}
        evidence["fold_disagreement"] = bool(folds) and not winners
        selected = action(root, s, "control")["selected"]
    else:
        selected = "flat"
    evidence["sources"] = project.leads(card, dict(selected=selected))
    return evidence


def freeze(root, s, job, card, row, folder):
    from . import project

    if job["native_trials"]:
        card = dict(card, trials=card["trials"] - job["native_trials"], save_query=True)
        if row["stage"] == "control":
            from .open_search import export

            export(
                folder / "exchange",
                Path(job["data"]),
                dict(card, trials=job["native_trials"]),
            )
    policy = "adaptive"
    if row["stage"] == "control":
        policy = "strong"
        # No proposal slots in this independent baseline. Preserve the user's explicit starter.
        card = {k: v for k, v in card.items() if k != "specialist"}
        effort, reason = "card", "Independent starter portfolio"
    else:
        evidence = action(root, s, "research") if "research" in s["completed"] else {}
        spent = next(
            (
                a["ended"] - a["started"]
                for a in s["attempts"]
                if a["stage"] == "control" and a.get("outcome") == "done"
            ),
            0,
        )
        effort, reason = depth(job, card, evidence, row["until"] - time.time(), spent)
    run = folder / "run"
    # Scale the internal scheduling windows to the wall time still available.
    seconds = min(card["seconds"], row["until"] - time.time() - 0.25)
    if seconds <= 0:
        raise TimeoutError("No fit time remaining")
    card = dict(card, seconds=seconds)
    save(folder / "card.json", card)
    key = project.freeze(
        run, Path(job["data"]), card, policy=policy, effort=effort, review=False
    )
    choice = load(run / "choice.json", key)
    if choice["data"] != job["inputs"]["data"]:
        raise ValueError("Unexpected data")
    result = dict(
        receipt=key,
        selected=choice["selected"],
        check=choice["check"],
        effort=effort,
        rationale=reason,
    )
    if card["domain"] != "market":
        d = load(run / "arena/decision.json", choice["arena"])["decision"]
        extra = d["effort"].get("exploration")
        if extra:
            result["exploration"] = dict(
                attempts=len(extra["records"]),
                measured=sum(r["status"] == "measured" for r in extra["records"]),
                seconds=sum(r["seconds"] for r in extra["records"]),
                stop=extra["stop"],
            )
        starter = d["strong"]
        result.update(
            starter=starter,
            starter_score=d["check"][starter],
            starter_signature=d["check_signatures"][starter],
            trials=len(d["trials"]),
            extension=d["effort"]["status"],
        )
    return result


def audit(root, s, job, card, folder):
    from . import project
    from .report import text

    if "native" in s:
        from .handoff import audit as compare

        return compare(root, s, job, card, folder)
    decision = s["decision"]
    ref = s["completed"][decision["stage"]]
    # A crash can leave a partial report. Never reuse that workspace or change candidates.
    run = folder / "run"
    origin = root / ref["directory"] / "run"
    shutil.copytree(origin, run)
    key = decision["receipt"]
    recipe = load(run / "choice.json", key)["card"]
    save(folder / "card.json", recipe)
    report = project.verify(run, Path(job["data"]), recipe, key)
    if (
        report["selected"] != decision["selected"]
        or report["check"] != decision["check"]
    ):
        raise ValueError("Inconsistent frozen decision")
    lines = [
        "# " + text(card["goal"]),
        "",
        "## Delivery",
        "",
        f"Selected **{text(report['selected'])}** · {decision['reason']}.",
        f"Development {report['check']:.8g} · held {text(report['metric'])} **{report['score']:.8g}**.",
        "",
        "[Verified report](run/report.md) · [Task card for replay](card.json)",
        "",
        "## Search history",
        "",
        "| Stage | Result | Seconds |",
        "| --- | --- | ---: |",
    ]
    for a in s["attempts"][:-1]:
        lines.append(
            f"| {a['stage']} | {a['outcome']} | {a['ended'] - a['started']:.2f} |"
        )
    for k in ("control", "search"):
        if k in s["completed"]:
            r = action(root, s, k)
            lines += [
                "",
                f"**{k.title()}** · {text(r['selected'])} · {r['check']:.8g} on development.",
                f"Depth `{r['effort']}`. {r['rationale']}.",
            ]
            if "trials" in r:
                lines += [
                    f"Ordinary proposals tested {r['trials']} · extension {r['extension']}."
                ]
            if "exploration" in r:
                x = r["exploration"]
                lines.append(
                    f"Inner-fold proposals measured {x['measured']} / {x['attempts']} in {x['seconds']:.3f}s. Stop reason — {x['stop']}."
                )
    if "search" in s["completed"] and card["domain"] != "market":
        search = root / s["completed"]["search"]["directory"] / "run"
        detail = read(search / "arena/decision.json")["decision"]
        if detail["trials"]:
            lines += [
                "",
                "## Development contrasts",
                "",
                "Positive relative gains favor the candidate. Each comparison uses its own parent.",
                "",
                "| Proposal | Parent | Relative gain | Stable across halves | Seconds |",
                "| --- | --- | ---: | --- | ---: |",
            ]
            for t in detail["trials"]:
                gain = t["gain_vs_parent"]
                label = "unknown" if gain is None else f"{gain:+.2%}"
                stable = "yes" if t["paired"]["stable"] else "no"
                lines += [
                    f"| {text(t['id'])} | {text(t['parent'])} | {label} | {stable} | {t['seconds']:.3f} |"
                ]
            lines += [
                "",
                f"[Full tests and mechanisms](../{search.parent.name}/run/arena/decision.json)",
            ]
    for stage, reason in s["skipped"].items():
        lines += ["", f"Skipped {stage} ({reason})."]
    if "research" in s["completed"]:
        study = action(root, s, "research")
        lines += ["", "## Follow-up checks", ""]
        for r in study["sources"]:
            lines += [f"- {text(r['title'])}. {text(r['control'])} {text(r['reject'])}"]
        lines += [
            "",
            f"[Source records and diagnostics](../{s['completed']['research']['directory']}/result.json)",
        ]
    if "web" in s["completed"]:
        lines += ["", "## Unreviewed public leads", ""]
        for source, r in action(root, s, "web").items():
            lines.append(f"- {source} · {r['status']} · {len(r['items'])} records")
            duplicates = r.get("repeated_title_groups", [])
            if duplicates:
                lines.append(
                    f"  - {len(duplicates)} repeated title group(s). Check versions before counting independent evidence."
                )
            if "expanded" in r:
                other = r["expanded"]
                if "coverage" in other:
                    lines.append(
                        f"  - Wider search · {len(other['direct'])} matches shown from {other['coverage']} titles. "
                        "Compare both lists before following a lead."
                    )
                else:
                    lines.append(
                        "  - Wider search unavailable. Inspect the core search separately."
                    )
        lines += [
            "",
            f"[Metadata only](../{s['completed']['web']['directory']}/result.json). No external code executed.",
        ]
    lines += [
        "",
        "## Reproduce the frozen decision",
        "",
        "From the checkout, set RUN to this report's directory and DATA to the original input.",
        "",
        "```bash",
        f'python -m rigorml auto verify "$RUN/run" "$DATA" "$RUN/card.json" --expect {key}',
        "```",
        "",
    ]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return dict(
        receipt=key,
        selected=report["selected"],
        score=report["score"],
        metric=report["metric"],
        report_sha256=sha(folder / "report.md"),
    )


def work(root):
    s = read(root / "status.json")
    row = s["attempts"][-1]
    if os.name == "nt":
        from .windows import wait_for_assignment

        wait_for_assignment(root / row["directory"], row["until"])
    # Keep the stage bounded even when the parent process dies.
    timer = threading.Timer(max(0, row["until"] - time.time()), os._exit, args=(124,))
    timer.daemon = True
    timer.start()
    job = check(root, s)
    card = load(Path(job["card"]), job["inputs"]["card"])
    folder = root / row["directory"]
    stage = row["stage"]
    if stage == "research":
        result = investigate(root, s, card)
    elif stage == "web":
        from .inquiry import lookup

        result = lookup(job["public_topic"])
    elif stage in ("control", "search"):
        result = freeze(root, s, job, card, row, folder)
    elif stage == "audit":
        result = audit(root, s, job, card, folder)
    else:
        raise ValueError("Unknown stage")
    save(folder / "result.json", result)


if __name__ == "__main__":
    work(Path(sys.argv[1]))
