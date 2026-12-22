"""Small, read-only Studio views over private unattended and council records."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from ..auto.seal import encode, publish
from . import outcomes

STAGES = ("control", "research", "web", "search", "audit")
ROLES = ("direct", "mathematician", "researcher", "inventor", "skeptic", "engineer")
BAD = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    IndexError,
    OverflowError,
    RecursionError,
)


def number(n):
    if type(n) not in (int, float) or not math.isfinite(n):
        raise ValueError("Invalid measurement")
    return n


def tag(s):
    if not isinstance(s, str) or not re.fullmatch(r"[a-zA-Z0-9_+.:-]{1,90}", s):
        raise ValueError("Invalid identifier")
    return s


def digest(s):
    if not isinstance(s, str) or not re.fullmatch("[0-9a-f]{64}", s):
        raise ValueError("Invalid digest")
    return s


def local(root, name, expected=None, *, decode=True):
    """Fixed relative filenames only. Never chase paths from a task card or request."""
    path = root
    for part in Path(name).parts:
        if part in ("..", ".", "/") or Path(part).anchor:
            raise ValueError
        path = path / part
        if path.is_symlink():
            raise ValueError
    if not path.is_file():
        raise ValueError
    limit = 4 * 1024 * 1024
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit or (
        expected is not None and hashlib.sha256(data).hexdigest() != digest(expected)
    ):
        raise ValueError
    return json.loads(data) if decode else data


def artifact(root, state, stage, name="result.json", **opts):
    item = state["completed"][stage]
    directory = item["directory"]
    if not re.fullmatch(r"[0-9]{3,}-" + stage, directory):
        raise ValueError
    key = item["digest"] if name == "result.json" else item["files"][name]
    return local(root, directory + "/" + name, digest(key), **opts)


def activity(root, status):
    if status not in ("running", "starting"):
        return tag(status)
    path = root / ".lock"
    if path.is_symlink() or not path.is_file():
        return "interrupted"
    try:
        if os.name == "nt":
            from ..auto.windows import claim

            claim(path, probe=True).close()
        else:
            import fcntl

            with path.open("rb") as f:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return status
    except (ImportError, OSError):
        return "unknown"
    return "interrupted"


def recipes(parts, card):
    return [
        dict(
            model=tag(card["control"]["kind"] if v["model"] == "user" else v["model"]),
            operator=tag(v["operator"]),
            weight=number(v["weight"]),
        )
        for v in parts
    ]


def arena(root, s, stage, choice):
    row = artifact(root, s, stage, "run/arena/decision.json")
    if choice["arena"] != s["completed"][stage]["files"]["run/arena/decision.json"]:
        raise ValueError
    info = artifact(root, s, stage, "run/arena/proposals.json")
    if (
        row["artifacts"]["proposals.json"]
        != s["completed"][stage]["files"]["run/arena/proposals.json"]
    ):
        raise ValueError
    profile = info["profile"]
    d = row["decision"]
    if d["chosen"] != choice["selected"] or d["check_score"] != choice["check"]:
        raise ValueError
    scores = dict(d["check"])
    tests = []
    for trial in d["trials"]:
        k = tag(trial["id"])
        pair = trial["paired"]
        scores[k] = pair["candidate"]
        if trial.get("blend"):
            scores[k + "+strong"] = trial["blend"]["candidate"]
        tests.append(
            dict(
                id=k,
                parent=tag(trial["parent"]),
                branch=tag(trial["branch"]),
                method=tag(trial["method"]),
                seconds=number(trial["seconds"]),
                base=number(pair["control"]),
                score=number(pair["candidate"]),
                stable=bool(pair["stable"]),
                blend=number(scores[k + "+strong"])
                if k + "+strong" in scores
                else None,
            )
        )
    scores[d["chosen"]] = d["check_score"]
    points = [
        [round(number(x["seconds"]), 4), number(scores[x["incumbent"]])]
        for x in d["trajectory"]
        if x["incumbent"] in scores
    ]
    pieces = {
        k: [number(row["layout"][k][f]) for f in ("rows", "units")]
        for k in ("search", "check", "audit")
    }
    return dict(
        models=recipes(d["recipes"], choice["card"]),
        backup=recipes(d["backup_recipes"], choice["card"]),
        layout=pieces,
        gap=number(row["layout"]["gap_rows"]),
        quarantine=len(info["quarantine"]),
        traits={
            k: number(profile["traits"][k])
            for k in ("repeated", "effective_rank", "concentration")
        },
        points=points,
        trials=tests,
        planned=len(d["proposals"]),
        unfitted=[tag(k) for k, v in d["proposals"].items() if not v["fitted"]],
        extension=tag(d["effort"]["status"]),
        predictions=digest(row["artifacts"]["forecasts.npz"]),
    )


def projection(root, card_path=None):
    s = local(root, "status.json")
    job = local(root, "request.json", digest(s["request"]))
    if job["deadline"] != s["deadline"]:
        raise ValueError
    view = dict(
        status=activity(root, s["status"]),
        wall=number(job["wall_seconds"]),
        reserve=number(job.get("reserve_seconds", job["wall_seconds"] * 0.30)),
        started=number(job["started"]),
        deadline=number(job["deadline"]),
        spent=number(s["search_seconds"]),
        request=digest(s["request"]),
        data=digest(job["inputs"]["data"]),
        code=digest(job["implementation"]["helpers"]["autowork"]),
        attempts=[],
        skipped=[tag(k) for k in s["skipped"]],
        stages=[k for k in STAGES if k in s["completed"]],
    )
    if (
        view["wall"] <= 0
        or view["spent"] < 0
        or view["started"] + view["wall"] != view["deadline"]
    ):
        raise ValueError
    card = {}
    if card_path:
        # Only this separate, explicit opt-in may display the task text.
        if card_path.is_symlink():
            raise ValueError
        card = local(card_path.parent, card_path.name, digest(job["inputs"]["card"]))
        view.update(title=str(card["goal"])[:180], cap=number(card["seconds"]))
    for a in s["attempts"]:
        if a["stage"] not in STAGES:
            raise ValueError
        view["attempts"].append(
            dict(
                stage=a["stage"],
                start=number(a["started"]),
                end=number(a["ended"]) if "ended" in a else None,
                outcome=tag(a.get("outcome", view["status"])),
            )
        )
    charged = sum(
        max(0, a["end"] - a["start"])
        for a in view["attempts"]
        if a["end"] is not None and a["stage"] in ("control", "search")
    )
    if not math.isclose(charged, view["spent"], abs_tol=1e-6):
        raise ValueError
    if "review_started" in s:
        view["review_start"] = number(s["review_started"])
        view["review_end"] = number(s["review_ended"]) if "review_ended" in s else None
    if view["status"] == "review":
        view["next"] = (
            "native" if "exchange" in s and "review_ended" not in s else "audit"
        )
    if "research" in s["completed"]:
        from .projects import curated
        from ..papers import load

        study = artifact(root, s, "research")
        ids = curated()
        refs = load()
        view["sources"] = []
        for r in study["sources"]:
            key = r["id"]
            if key in ids:
                view["sources"].append(dict(method=key, title=ids[key]))
            elif key.startswith("paper:") and key[6:] in refs:
                view["sources"].append(
                    dict(paper=key[6:], title=refs[key[6:]]["title"])
                )
        view["unlisted"] = len(study["sources"]) - len(view["sources"])
        view["analogies"] = len(study.get("related", {}).get("matches", []))
    if "web" in s["completed"]:
        results = artifact(root, s, "web")
        view["web"] = {
            k: dict(status=tag(results[k]["status"]), count=len(results[k]["items"]))
            for k in ("crossref", "github", "proceedings") if k in results
        }
    candidates = {}
    for k in ("control", "search"):
        if k not in s["completed"]:
            continue
        result = artifact(root, s, k)
        choice = artifact(root, s, k, "run/choice.json")
        if (
            result["receipt"] != s["completed"][k]["files"]["run/choice.json"]
            or choice["data"] != view["data"]
            or choice["selected"] != result["selected"]
            or choice["check"] != result["check"]
        ):
            raise ValueError
        card = choice["card"]
        view.update(
            domain=tag(card["domain"]),
            metric=tag(card["contract"]["metric"]),
            split=tag(card["contract"]["split"]),
        )
        if view["domain"] == "market":
            info = choice["detail"]
            order = info.get("method_order", list(info["development"]))
            if set(order) != set(info["development"]) or len(set(order)) != len(order):
                raise ValueError("Invalid rule list")
            extra = dict(
                support=number(card["contract"]["min_check_actions"]),
                periods=number(card["contract"]["check_sessions"]),
                labels=number(info["fit_rows"]),
                featureCount=len(info["features"]),
                rank=number(info["feature_rank"]),
                rules=[
                    dict(
                        id=tag(name),
                        score=number(r["net_bps"]),
                        actions=number(r["actions"]),
                        positive=number(r["positive_sessions"]),
                    )
                    for name in order
                    for r in [info["development"][name]]
                ],
                predictions=digest(choice["actions"]),
            )
        else:
            extra = arena(root, s, k, choice)
        candidates[k] = dict(
            name=tag(result["selected"]),
            check=number(result["check"]),
            effort=tag(result["effort"]),
            **extra,
        )
    view["candidates"] = candidates
    if view["status"] in ("running", "starting", "ready", "stopped", "interrupted"):
        current = (
            s["stage"]
            if s["status"] == "running"
            and s["attempts"]
            and "ended" not in s["attempts"][-1]
            else None
        )
        view["next"] = next(
            (
                stage
                for stage in STAGES
                if (stage != "control" or card.get("domain") != "market")
                and stage not in s["completed"]
                and stage not in s["skipped"]
                and stage != current
                and (stage != "web" or job["public_topic"])
                and (stage != "search" or card.get("trials", 1))
                and ("decision" not in s or stage == "audit")
            ),
            None,
        )
    if "decision" in s:
        decision = local(root, "decision.json")
        k = decision["stage"]
        if (
            decision != s["decision"]
            or k not in candidates
            or {key: v for key, v in decision.items() if key not in ("stage", "reason")}
            != artifact(root, s, k)
            or decision["selected"] != candidates[k]["name"]
            or decision["check"] != candidates[k]["check"]
        ):
            raise ValueError
        view.update(pick=k, receipt=digest(decision["receipt"]))
    if s["status"] == "complete":
        result = artifact(root, s, "audit")
        if "native" in s:
            key = digest(s["native"]["receipt"])
            choice = local(root, "native/choice.json", key)
            compare = artifact(root, s, "audit", "comparison.json")
            name = tag(choice["selected"])
            selected = decision["selected"] if name == "incumbent" else name
            pair = compare["comparisons"][0]
            if (pair["candidate"] != name or pair["control"] != "incumbent"
                    or compare["control"] != "incumbent" or choice["control"] != "incumbent"):
                raise ValueError("Wrong primary comparison")
            if (
                s["final"] != result
                or result["receipt"] != key
                or compare["receipt"] != key
                or name != compare["selected"]
                or result["selected"] != selected
                or result["metric"] != view["metric"]
                or compare["metric"] != view["metric"]
                or result["check"] != choice["check"][name]["score"]
                or compare["scores"][name] != result["score"]
                or choice["data"] != view["data"]
                or result["report_sha256"]
                != s["completed"]["audit"]["files"]["report.md"]
                or not artifact(root, s, "audit", "report.md", decode=False)
            ):
                raise ValueError
            view.update(
                receipt=key,
                external=True,
                comparison=[
                    dict(
                        name=tag(label),
                        check=number(item["score"]),
                        score=number(compare["scores"][label]),
                        chosen=label == name,
                    )
                    for label, item in choice["check"].items()
                ],
                interval=outcomes.interval(pair),
                reference=tag(decision["selected"]),
                unchanged=name == "incumbent",
                score=number(result["score"]),
                baseline=number(compare["scores"]["incumbent"]),
                ended=number(s["ended"]),
                report=digest(result["report_sha256"]),
                folder=s["completed"]["audit"]["directory"],
            )
            if name != "incumbent":
                view["pick"] = "native"
                candidates["native"] = dict(
                    name=name,
                    check=number(result["check"]),
                    effort="original",
                    predictions=digest(choice["forecasts"]),
                    layout=candidates[k]["layout"],
                    traits=candidates[k]["traits"],
                    gap=candidates[k]["gap"],
                    quarantine=candidates[k]["quarantine"],
                )
            view["outcome"] = outcomes.summarize(view)
            return view
        report = artifact(root, s, "audit", "run/summary.json")
        meta = s["completed"]["audit"]["files"]
        local_report = artifact(root, s, "audit", "report.md", decode=False)
        if (
            s["final"] != result
            or result["receipt"] != view["receipt"]
            or report["receipt"] != view["receipt"]
            or result["score"] != report["score"]
            or report["selected"] != decision["selected"]
            or result["selected"] != report["selected"]
            or result["metric"] != view["metric"]
            or report["metric"] != view["metric"]
            or decision["check"] != report["check"]
            or meta["report.md"] != result["report_sha256"]
            or not local_report
        ):
            raise ValueError
        audit = report["audit"]
        market = view["domain"] == "market"
        base = (
            audit["scores"]["flat"]["net_bps"] if market else audit["scores"]["strong"]
        )
        score = (
            audit["scores"][report["selected"]]["net_bps"]
            if market
            else audit["scores"]["selected"]
        )
        if score != report["score"]:
            raise ValueError
        view.update(
            score=number(score),
            baseline=number(base),
            ended=number(s["ended"]),
            report=digest(result["report_sha256"]),
            folder=s["completed"]["audit"]["directory"],
        )
        if market:
            view.update(
                matched=number(audit["matched"]), scheduled=number(audit["scheduled"]),
                history=number(audit["history"]),
            )
            view["reference"] = "flat"
            rules = candidates[view["pick"]]["rules"]
            if set(audit["scores"]) != {r["id"] for r in rules}:
                raise ValueError("Mismatched market rules")
            for item in rules:
                row = audit["scores"][item["id"]]
                item["audit"] = {key: number(row[key]) for key in (
                    "actions", "unresolved", "midpoint_bps", "gross_bps", "net_bps",
                    "late_net_bps", "stress_fee_bps"
                )}
        else:
            view["interval"] = outcomes.interval(audit["paired"]["strong"])
            view["reference"] = tag(audit["strong"])
            view["unchanged"] = audit["changed_predictions"] == 0 and base == score
        view["outcome"] = outcomes.summarize(view)
        if (root / "studio-profile.json").exists():
            try:
                wrapper = local(root, "studio-profile.json")
                profile = wrapper["profile"]
                if (
                    hashlib.sha256(encode(profile)).hexdigest() != wrapper["sha256"]
                    or profile["predictions"] != candidates[view["pick"]]["predictions"]
                    or profile["rows"] <= 0
                    or profile["seconds"] < 0
                    or market
                ):
                    raise ValueError
                if (
                    profile["receipt"] != view["receipt"]
                    or profile["data"] != view["data"]
                ):
                    raise ValueError
                view["profile"] = {
                    key: number(profile[key])
                    for key in ("rows", "seconds", "missing", "columns", "rank")
                }
                view["profile"]["distribution"] = [
                    number(n) for n in profile["distribution"]
                ][:12]
                view["profile"]["classes"] = bool(profile["classes"])
            except BAD:
                view["profile"] = {"error": True}
    return view


def panel_snapshot(path):
    """Local Arena nominations or archived, batched council receipts. Never expose a prompt or reason."""
    data = local(path.parent, path.name)
    batches = (
        data.get("costs")
        if "choices" in data
        else [dict(receipts=data["receipts"], tasks=[None])]
    )
    rows = []
    for group in batches:
        for record in group["receipts"]:
            role = record.get("role")
            if role not in ROLES:
                continue
            calls = record.get("usage") or []
            proposals = set()
            for task in group["tasks"]:
                votes = (
                    data["choices"].get(task, {})
                    if task is not None
                    else data.get("nominations", {})
                )
                if votes.get(role, {}).get("id"):
                    proposals.add(tag(votes[role]["id"]))
            rows.append(
                dict(
                    proposals=sorted(proposals),
                    role=role,
                    tasks=len(group["tasks"]),
                    seconds=number(record["seconds"]),
                    inputs=sum(number(x["input_tokens"]) for x in calls)
                    if calls
                    else None,
                    outputs=sum(number(x["output_tokens"]) for x in calls)
                    if calls
                    else None,
                )
            )
    return rows


def snapshot(root=None, card=None, panel=None):
    if not root and not panel:
        return None
    try:
        out = projection(root, card) if root else {}
        if panel:
            try:
                out["panel"] = panel_snapshot(panel)
            except BAD:
                out["panel_error"] = True
        encode(out)
        return out
    except BAD:
        return {"error": True}


def measure(root, data, expect):
    """Measure the shipped batch predictor, including preprocessing and refit. Never run from an HTTP handler."""
    import numpy as np
    from ..arena import bundle
    from ..auto.seal import sha

    view = projection(root)
    if (
        view.get("receipt") != expect
        or not view.get("report")
        or view.get("external")
        or view["domain"] == "market"
        or sha(data) != view["data"]
    ):
        raise ValueError(
            "Provide a completed supervised study, matching input and final receipt"
        )
    run = root / view["folder"] / "run"
    choice = local(run, "choice.json", expect)
    row, frame, d = bundle.load(run / "arena", data, choice["arena"])
    control = bundle.supplied(d, row["config"].get("control"))
    start = time.monotonic()
    predictions = bundle.forecast(
        d, frame, row["config"], row["decision"]["recipes"], control=control
    )
    seconds = time.monotonic() - start
    with np.load(run / "arena/forecasts.npz", allow_pickle=False) as outputs:
        if not np.allclose(predictions, outputs["selected"], atol=1e-8, rtol=1e-7):
            raise ValueError("Prediction parity failed")
    x = d.x.iloc[d.search]
    y = d.y[d.search]
    counts = np.bincount(y) if d.width > 1 else np.histogram(y, bins=10)[0]
    values = sorted(counts, reverse=True)[:12] if d.width > 1 else counts
    profile = dict(
        receipt=expect,
        predictions=view["candidates"][view["pick"]]["predictions"],
        data=view["data"],
        seconds=seconds,
        rows=len(predictions),
        columns=len(x.columns),
        missing=float(x.isna().mean().mean()),
        rank=view["candidates"][view["pick"]]["traits"]["effective_rank"],
        distribution=[int(n) for n in values],
        classes=d.width > 1,
    )
    if sha(data) != view["data"]:
        raise ValueError("Dataset changed")
    publish(
        root / "studio-profile.json",
        encode(
            dict(profile=profile, sha256=hashlib.sha256(encode(profile)).hexdigest())
        ),
    )
    return profile
