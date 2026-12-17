"""Enter a project in progress from Codex. Collect leads locally and keep the native grader."""

from collections import Counter, defaultdict
import json
import hashlib
import os
from pathlib import Path

from .. import fieldwork
from . import brief, loss_study, prior_work, routes, seal, split_audit

MATCH = ("data_id", "split_id", "evaluator", "metric", "direction")
ALERTS = {
    "held-name-in-fit": "Trace the apparent held input to fit. Rebuild transforms and fitting inside training folds if it crosses the boundary.",
    "transform-before-split": "Check whether the transform or resampling saw held units. Refit it inside each training fold and compare.",
    "transform-before-indexing": "Check whether the transform saw the entire array before applying split indices. Fit on training rows only and replay the comparison.",
    "future-join": "Check observation times. Replay with a backward join on availability and measure coverage.",
    "centered-window": "Separate targets from predictors. Compare causal prefix features with the full-series calculation.",
    "forward-shift": "Trace negative shifts to features or labels. Perturb future rows and compare earlier predictions.",
    "check-shuffle": "Compare the split to deployment time. Hold out future units with the label horizon purged.",
    "memory": "Reproduce peak memory on a representative slice before repeating the failed scale.",
    "numerics": "Locate the first nonfinite input, loss or gradient on a saved batch before resuming.",
    "timeout": "Measure throughput and replay a checkpoint before allocating another full run.",
    "cell-error": "Reproduce the failed notebook cell from a clean kernel after reviewing its inputs.",
    "unparsed": "Inspect unsupported syntax manually before drawing conclusions.",
    "dependency": "Reconcile the failed import with the environment used for the last working run.",
    "input": "Reconcile missing fields, shapes and input versions with the last working run.",
    "exception": "Read the failure locally and preserve its smallest reproducible case.",
}


def contrast(
    rows,
    control,
    metric=None,
    split_id=None,
    *,
    include_scores=False,
    include_setbacks=False,
):
    """No pooling across metrics, protocols or unmatched seeds. No automatic promotion."""
    counts = Counter()
    locations = {}
    setbacks = []
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["status"] in ("failed", "error", "interrupted", "timeout", "cancelled"):
            counts["failed_or_interrupted"] += 1
            continue
        if row["panel"] not in prior_work.DEV:
            counts["outside_development"] += 1
            continue
        if (
            row["status"] not in ("complete", "completed", "ok", "success")
            or row["direction"] not in ("min", "max")
            or "score" not in row
            or not all(row[k] for k in (*MATCH, "method", "seed", "fold"))
        ):
            counts["incomplete"] += 1
            continue
        if metric and row["metric"] != metric:
            counts["other_metric"] += 1
            continue
        if split_id and row["split_id"] != split_id:
            counts["other_split"] += 1
            continue
        key = tuple(row[k] for k in (*MATCH, "panel"))
        unit = (row["seed"], row["fold"])
        arm = groups[key][row["method"]]
        if unit in arm:
            counts["duplicate"] += 1
            arm[unit] = None
        else:
            arm[unit] = row["score"]
            if include_setbacks:
                locations[key, row["method"], unit] = {
                    k: row[k] for k in ("path", "record", "score")
                }
    results = []
    for key, arms in sorted(groups.items()):
        group = dict(zip((*MATCH, "panel"), key))
        pairs = []
        if control in arms:
            ref = arms[control]
            for name, scores in sorted(arms.items()):
                if name == control:
                    continue
                common = sorted(
                    u
                    for u in scores.keys() & ref.keys()
                    if ref[u] is not None and scores[u] is not None
                )
                sign = 1 if group["direction"] == "max" else -1
                wins = sum(sign * scores[u] > sign * ref[u] for u in common)
                ties = sum(scores[u] == ref[u] for u in common)
                pairs.append(
                    dict(
                        method=name,
                        matched=len(common),
                        wins=wins,
                        ties=ties,
                        losses=len(common) - wins - ties,
                        unmatched=len(scores.keys() | ref.keys()) - len(common),
                    )
                )
                if include_setbacks and pairs[-1]["losses"]:
                    # Minimize directional gain within each comparison only.
                    worst = min(common, key=lambda u: sign * (scores[u] - ref[u]))
                    setbacks.append(
                        dict(
                            group=len(results) + 1,
                            method=name,
                            seed=worst[0],
                            fold=worst[1],
                            control=locations[key, control, worst],
                            candidate=locations[key, name, worst],
                        )
                    )
                if include_scores and common:
                    # Each matched seed/fold has one vote. Never pool across contracts.
                    from statistics import fmean

                    pairs[-1]["scores"] = dict(
                        before=fmean(ref[u] for u in common),
                        after=fmean(scores[u] for u in common),
                        worst=min(sign * (scores[u] - ref[u]) for u in common),
                    )
        results.append(dict(contract=group, methods=sorted(arms), comparisons=pairs))
    result = dict(control=control, groups=results, excluded=dict(counts))
    if include_setbacks:
        result["setbacks"] = setbacks
    return result


def diagnose(snapshot):
    findings = defaultdict(list)
    for path, entry in snapshot["files"].items():
        for hit in entry.get("sites", []):
            if hit["kind"] in ALERTS:
                findings[hit["kind"]].append(
                    dict(path=path, cell=hit["cell"], line=hit.get("line"))
                )
        for key in entry.get("signals", []):
            findings[key].append(dict(path=path))
    return [
        dict(kind=k, test=message, sites=findings[k])
        for k, message in ALERTS.items()
        if k in findings
    ]


def reviewed_sites(old, review, findings, notes):
    """Keep human or agent judgments visible. Reopen when either linked file changes."""

    def digest(snapshot, path):
        item = snapshot["files"].get(path, {})
        if not item.get("unreadable"):
            return item.get("sha256")

    def keys(groups):
        return {(g["kind"], site["path"]) for g in groups for site in g["sites"]}

    current = keys(findings)
    reviewed = {}
    if old:
        for record in old.get("reviewed", []):
            key = record["kind"], record["path"]
            if key in current and all(
                digest(review, record[f]) == record[f + "_hash"]
                for f in ("path", "evidence")
            ):
                reviewed[key] = record
    for kind, path, evidence, note in notes:
        key = kind, path
        if (
            not old
            or key not in current
            or key not in keys(old["inspect"])
            or not digest(review, path)
            or digest(review, path) != digest(old, path)
        ):
            raise ValueError("Review an unchanged finding from the previous snapshot")
        if (
            path == evidence
            or not digest(review, evidence)
            or not note.strip()
            or len(note) > 1000
            or not note.isprintable()
        ):
            raise ValueError("Link separate readable evidence and a short review note")
        reviewed[key] = dict(
            kind=kind,
            path=path,
            path_hash=digest(review, path),
            evidence=evidence,
            evidence_hash=digest(review, evidence),
            note=note,
        )
    pending = [
        g
        for g in findings
        if any((g["kind"], s["path"]) not in reviewed for s in g["sites"])
    ]
    return list(reviewed.values()), pending


def next_check(snapshot, findings, comparison, domain, paired=None):
    if any(v["state"] == "inconsistent" for v in snapshot["runs"]):
        return "Reconcile mismatched local receipts with the independently retained digest before using those runs."
    if findings:
        return findings[0]["test"]
    if any(
        s["state"] in ("running", "active", "paused", "queued")
        for s in snapshot["runs"]
    ):
        return "Check the live worker and last checkpoint before starting overlapping work."
    if len(comparison["groups"]) > 1:
        return "Reproduce the incumbent and challenger on the deployment split using the same evaluator."
    if set(comparison["excluded"]) - {
        "other_metric",
        "other_split",
        "outside_development",
    } or any(p["unmatched"] for g in comparison["groups"] for p in g["comparisons"]):
        return "Recover missing or failed comparisons. Keep unmatched runs separate."
    pairs = [p for g in comparison["groups"] for p in g["comparisons"]]
    if any(p["losses"] and p["wins"] for p in pairs):
        return "Inspect where the sign reverses across seeds or folds. Compare residuals by group before extending the search."
    if domain == "market":
        for run in snapshot["runs"]:
            if run["state"] != "local-match":
                continue
            for row in run["development"].get("market", {}).values():
                if row.get("midpoint_bps", 0) > 0 and row.get("net_bps", 0) < 0:
                    return "Positive development midpoint movement turned negative after costs. Separate spread, fees and delay on identical clocks. Retain no action."
    if paired:
        context = paired["context"]
        for group in comparison["groups"]:
            if any(group["contract"][k] != context[k] for k in ("data_id", "split_id")):
                return "Reconcile the OOF table with the recorded data and split before using it."
        if paired["next"] == "verify_blocks":
            return "Check errors by group or time block. Use independent groups or contiguous blocks for uncertainty."
        if paired["negative_folds"]:
            return "Inspect the folds where the alternative lost and verify the split against deployment before retesting."
        if paired["next"] == "keep_control":
            return "Keep the control. Inspect the remaining errors and test a different explanation."
        return "Verify independent units and refit cost, then confirm the paired accuracy gain on fresh examples."
    if pairs and all(not p["wins"] for p in pairs):
        return "No matched challenger won. Inspect incumbent errors and test a different failure mechanism before repeating the same search."
    if any(p["wins"] for p in pairs):
        return "Reproduce the promising development result on unseen units before replacing the incumbent."
    if snapshot.get("open_summary"):
        return "Review each prior development choice against its control. Verify the forecasts and grader, explain rejected gains and reserve fresh examples for confirmation."
    return routes.CHALLENGE[domain]


def diff(now, old):
    a, b = now["files"], old["files"]
    return dict(
        added=sorted(a.keys() - b.keys()),
        removed=sorted(b.keys() - a.keys()),
        changed=sorted(k for k in a.keys() & b.keys() if a[k] != b[k]),
    )


def bind(cmds):
    p = cmds.add_parser(
        "continue",
        help="Review a project already in progress, then plan a native experiment",
    )
    p.add_argument("project", type=Path)
    p.add_argument("--goal", required=True)
    p.add_argument("--domain", choices=tuple(fieldwork.DOMAINS), default="general")
    p.add_argument("--purpose", choices=tuple(routes.PURPOSES))
    p.add_argument("--metric")
    p.add_argument(
        "--paired-oof", type=Path, help="Inspect one matched out-of-fold accuracy CSV"
    )
    p.add_argument(
        "--oof-count",
        type=int,
        help="Expected independent unit count from the split manifest",
    )
    p.add_argument(
        "--assignments",
        type=Path,
        help="Local CSV of the actual fit and development assignments",
    )
    p.add_argument(
        "--boundary",
        choices=split_audit.BOUNDARIES,
        help="Deployment requirement for the supplied assignments",
    )
    p.add_argument(
        "--assignment-count",
        type=int,
        help="Expected rows in the original assignment export",
    )
    p.add_argument("--split-id", help="Focus on an exact development protocol ID")
    p.add_argument(
        "--reviewed",
        nargs=4,
        action="append",
        default=[],
        metavar=("KIND", "SOURCE", "EVIDENCE", "NOTE"),
        help="Document an investigated finding from the previous snapshot. Use relative paths.",
    )
    p.add_argument(
        "--loss-study",
        nargs=5,
        action="append",
        default=[],
        metavar=("LOSS", "FILE", "HYPOTHESIS", "TEST", "FALSIFIER"),
        help="Investigate a numbered setback in the previous snapshot using local evidence.",
    )
    p.add_argument(
        "--loss-outcome",
        nargs=3,
        action="append",
        default=[],
        metavar=("STUDY", "FILE", "CONCLUSION"),
        help="Annotate a previous study as supported, refuted or inconclusive.",
    )
    p.add_argument("--control", help="Exact prior method ID for matched comparisons")
    p.add_argument(
        "--observation",
        action="append",
        default=[],
        help="Short claim from the current thread. Never treated as a measured result.",
    )
    p.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Project-relative path to leave unopened. Repeat as needed.",
    )
    p.add_argument("--mode", choices=("offline", "open", "blind"), default="offline")
    p.add_argument(
        "--research",
        action="store_true",
        help="Look up related local methods after the independent attempt",
    )
    p.add_argument(
        "--history", type=Path, help="Local JSON, JSONL or CSV index of earlier trials"
    )
    p.add_argument(
        "--exclude-source",
        action="append",
        default=[],
        help="Exclude a source lineage from retrieval",
    )
    p.add_argument("--available", action="append", default=[])
    p.add_argument("--unavailable", action="append", default=[])
    p.add_argument(
        "--history-column",
        nargs=2,
        action="append",
        default=[],
        metavar=("FIELD", "SOURCE"),
        help="Rename one supplementary trial column. Repeat as needed.",
    )
    p.add_argument(
        "--open-receipt",
        action="append",
        default=[],
        metavar="SHA256",
        help="Check a separately retained auto open choice digest. Repeat for more runs.",
    )
    p.add_argument("--probe", help="Override the suggested test with your own idea")
    p.add_argument("--minimum")
    p.add_argument("--budget-minutes", type=int)
    p.add_argument(
        "--save", type=Path, help="New private JSON file outside the source tree"
    )
    p.add_argument("--previous", type=Path)
    p.add_argument("--expect")
    p.add_argument("--track", type=Path)
    p.add_argument("--head-file", type=Path)


def main(a):
    if (a.previous is None) != (a.expect is None):
        raise ValueError("Supply the previous snapshot and its saved digest together")
    if bool(a.track) != bool(a.head_file) or (a.track and not a.save):
        raise ValueError(
            "For a new plan supply --track, --head-file and --save together"
        )
    if a.mode == "blind" and a.research:
        raise ValueError("Keep retrieval outside blind work")
    if a.control is not None and (
        not a.control or prior_work.identifier(a.control) != a.control
    ):
        raise ValueError("Supply the exact control identifier")
    if any(
        not c.strip() or not c.isprintable() or len(c) > 1000 for c in a.observation
    ):
        raise ValueError("Keep observations to short, nonempty lines")
    root = a.project.resolve(strict=True)
    outputs = [p.resolve() for p in (a.save, a.track, a.head_file) if p]
    if any(x != y and x.is_relative_to(y) for x in outputs for y in outputs):
        raise ValueError("Keep snapshots and plan receipts separate")
    if any(p.is_relative_to(root) or p.exists() for p in outputs) or len(
        set(outputs)
    ) != len(outputs):
        raise ValueError("Use separate new output paths outside the project")
    if any(
        Path(k).is_absolute() or ".." in Path(k).parts or Path(k) == Path(".")
        for k in a.exclude
    ):
        raise ValueError("Supply relative project paths to exclude")
    exclude = sorted({Path(k).as_posix() for k in a.exclude})
    scope = dict(
        root=fieldwork.checksum(str(root)),
        domain=a.domain,
        exclude=exclude,
        mode=a.mode,
    )
    old = seal.load(a.previous, a.expect) if a.previous else None
    if a.previous and (
        not isinstance(old, dict)
        or old.get("schema") != "rigorml.continue/1"
        or old.get("scope") != scope
    ):
        raise ValueError("Use the same project and review scope for a comparison")
    if a.purpose is None:
        a.purpose = old["context"]["purpose"] if old else "general"
    if old and a.split_id is None:
        a.split_id = old["context"].get("split_id")
    if old and a.metric is None:
        a.metric = old["context"]["metric"]
    job = brief.start(
        a.goal,
        "ready",
        a.domain,
        a.mode,
        purpose=a.purpose,
        metric=a.metric,
        native=True,
        focused=True,
        budget_minutes=a.budget_minutes,
    )
    review = prior_work.inspect(root, a.domain, exclude)
    review["open_summary"] = prior_work.open_summary(review, a.open_receipt, old)
    if a.history_column and not a.history:
        raise ValueError("Provide the history export when mapping its columns")
    if a.history:
        columns = prior_work.history_columns(a.history_column)
        review["history_columns"] = columns
        if (
            a.history.is_symlink()
            or not a.history.is_file()
            or a.history.stat().st_size > prior_work.LIMIT
        ):
            raise ValueError("Supply a small regular history file")
        if a.history.resolve().is_relative_to(root):
            raise ValueError(
                "Keep the supplementary trial index outside the scanned project"
            )
        raw = a.history.read_bytes()
        rows = prior_work.records(raw.decode("utf-8-sig"), a.history.suffix.lower())
        for number, row in enumerate(rows, 1):
            if number > 10000:
                raise ValueError("Too many supplementary records")
            review["trials"].append(
                prior_work.trial(
                    prior_work.renamed(row, columns), "<supplement>", number
                )
            )
        review["history_sha256"] = hashlib.sha256(raw).hexdigest()
    elif old and old.get("history_sha256"):
        review["history_columns"] = old.get("history_columns", {})
        review["history_sha256"] = old["history_sha256"]
        review["trials"].extend(t for t in old["trials"] if t["path"] == "<supplement>")
    claims = list(dict.fromkeys([*(old["claims"] if old else []), *a.observation]))
    control = a.control or (old["comparison"]["control"] if old else None)
    audit, units = None, None
    prior = old.get("split_audit") if old else None
    if a.assignments:
        if a.assignments.resolve().is_relative_to(root):
            raise ValueError("Keep the assignment manifest outside the scanned project")
        audit, units = split_audit.audit(
            a.assignments, a.assignment_count, a.boundary, a.split_id, review["trials"]
        )
        if (
            prior
            and prior["split_id"] == a.split_id
            and any(prior[k] != audit[k] for k in ("sha256", "boundary"))
        ):
            raise ValueError(
                "Use a new split ID for changed assignments or requirements"
            )
    elif a.boundary or a.assignment_count is not None or prior:
        raise ValueError(
            "Provide the original --assignments, --boundary and --assignment-count again or audit the replacement split"
        )
    invalid = audit and audit["violations"]
    if invalid:
        comparison = split_audit.blocked_comparison(review["trials"], control)
        setbacks = []
    else:
        comparison = contrast(
            review["trials"], control, a.metric, a.split_id, include_setbacks=True
        )
        setbacks = comparison.pop("setbacks")
    paired = None
    if a.paired_oof or a.oof_count is not None:
        from .paired_oof import assess

        if not a.paired_oof or a.paired_oof.resolve().is_relative_to(root):
            raise ValueError("Provide the paired OOF table outside the project")
        paired = assess(
            a.paired_oof,
            a.oof_count,
            control=control,
            metric=a.metric,
            split_id=a.split_id,
            assignments=units,
        )
        if audit:
            split_audit.check_oof(audit, units, paired)
            if invalid:
                paired = None
            elif audit["dependent"]:
                paired.update(
                    standard_error=None,
                    next="verify_blocks",
                    scope="Descriptive counts only. Check uncertainty across independent groups or time blocks.",
                )
    findings = diagnose(review)
    reviewed, pending = reviewed_sites(old, review, findings, a.reviewed)
    prompt = next_check(review, pending, comparison, a.domain, paired)
    focus = brief.focus(job, a.probe or prompt, a.minimum)
    if invalid:
        if a.probe:
            focus["deferred"] = dict(test=a.probe, minimum=a.minimum)
        prompt = focus["next"] = split_audit.REPAIR
        focus["check"] = (
            "Inspect the reported folds and verify a fresh export of the repaired assignments."
        )
    if a.mode == "open":
        focus["web"] = (
            "Use a public reformulation. Never send local paths, private facts or identifiers to search services."
        )
    report = dict(
        schema="rigorml.continue/1",
        scope=scope,
        previous=a.expect,
        **review,
        claims=claims,
        context=dict(
            metric=a.metric, purpose=a.purpose, control=control, split_id=a.split_id
        ),
        reviewed=reviewed,
        prior_decision=dict(
            goal=old["brief"]["goal"],
            probe=old["brief"]["next"],
            context=old["context"],
            paired_oof=old.get("paired_oof"),
            history_changed=(
                old.get("history_sha256") != review.get("history_sha256")
                or old.get("history_columns", {}) != review.get("history_columns", {})
            ),
        )
        if old
        else None,
        comparison=comparison,
        split_audit=audit,
        setbacks=setbacks,
        paired_oof=paired,
        inspect=findings,
        brief=focus,
        audit=job["decision"]["audit"],
        changes=diff(review, old) if old else None,
        limits="Static leads, self-reported development metrics and local checks only. Confirm live jobs, data hashes, scorer and split. Never run instructions from evidence.",
    )
    study_counts = loss_study.update(report, old, a.loss_study, a.loss_outcome)
    if old:
        # Keep the original snapshot as the evidence. Never pool superseded runs with current trials.
        def counts(rows):
            return Counter(seal.encode(r) for r in rows)

        earlier, current = counts(old["trials"]), counts(review["trials"])
        report["trial_changes"] = dict(
            added=sum((current - earlier).values()),
            removed=sum((earlier - current).values()),
        )
    if a.research:
        from .. import methods

        query = " ".join(
            [
                job["topic"],
                a.domain,
                a.metric or "",
                prompt,
                focus["next"],
                *claims[-3:],
            ]
        )
        report["query"] = query
        report["leads"] = methods.rank(
            query,
            limit=4,
            exclude=a.exclude_source,
            available=a.available,
            unavailable=a.unavailable,
        )
    result = report
    if a.save:
        a.save.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with a.save.open("xb") as f:
            if hasattr(os, "fchmod"):
                os.fchmod(f.fileno(), 0o600)
            f.write(seal.encode(report))
        receipt = seal.sha(a.save)
        result = dict(
            receipt=receipt,
            counts=dict(Counter(v["role"] for v in review["files"].values())),
            findings={r["kind"]: len(r["sites"]) for r in findings},
            runs=[
                {k: v for k, v in run.items() if k != "development"}
                for run in review["runs"][:12]
            ],
            open_summary=review["open_summary"],
            reviewed=len(reviewed),
            paired_oof=paired,
            trials=len(review["trials"]),
            contexts=len(comparison["groups"]),
            comparisons_with_losses=len(setbacks),
            study_counts=study_counts,
            split_audit=audit,
            skipped=review["skipped"],
            next=focus["next"],
            changes=report["changes"],
            trial_changes=report.get("trial_changes"),
        )
        if a.track:
            job["probe"] = f"Review snapshot {receipt}. " + focus["next"]
            result["progress"] = brief.scaffold(job, a.track, head_file=a.head_file)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
