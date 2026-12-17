"""Make a serial research queue under an active-time cap and an absolute release deadline."""

from datetime import datetime, timezone, timedelta
from hashlib import sha256
from math import floor, ceil
from pathlib import Path
import json

from .. import idea_memory as memory
from . import odds, seal

INTENSITIES = {
    "fast": "Return one short positive-value fit. Keep required work first.",
    "balanced": "Prioritize benefit per second in the selected portfolio.",
    "deep": "Start selected protected paths first so slow hypotheses reach a meaningful test.",
    "maximum": "Start with the largest expected benefit in the selected portfolio.",
    "adaptive": "Follow a measured win once, then prefer an unexplored branch when available.",
}


def priority(mode, done, branches):
    """Order the feasible portfolio. Never relax a dependency or required job."""
    if mode == "fast":
        return lambda x: (_price(x), -x["utility"])
    if mode == "balanced":
        return lambda x: (-x["utility"] / _price(x), -x["utility"], _price(x))
    if mode == "deep":
        return lambda x: (not x.get("path"), -x["utility"], _price(x))
    if mode == "adaptive":
        seen = [branches[row["id"]] for row in done]
        follow = None
        if seen and done[-1]["outcome"] == "win" and (len(seen) == 1 or seen[-2] != seen[-1]):
            follow = seen[-1]

        def order(item):
            branch = item["branch"]
            return (branch != follow, branch in seen, -item["utility"], _price(item))

        return order
    return lambda x: (-x["utility"], _price(x))


RESOURCES = ("threads", "ram_gib", "gpus", "vram_gib")
FIELDS = {
    "id",
    "method",
    "branch",
    "seconds",
    "upside",
    "downside",
    "prior_win",
    "host",
    "required",
    "baseline",
    "after_win",
    "after_pilot",
    "question",
    "runner",
    *RESOURCES,
}


def questions(domain, purpose, *, time_known=False):
    delivery = (
        "stress delays, costs and fills on later dates"
        if domain == "market"
        else "refit, replay and submit before the quota closes"
        if purpose == "competition"
        else "refit, validate, package and roll back"
    )
    return [
        "When is delivery due, in which time zone?"
        if time_known
        else "When is delivery due, in which time zone, and how much active compute is available?",
        "Which metric and minimum gain matter? Choose fast, balanced, deep, maximum, adaptive or fixed branch limits.",
        "Which hosts, CPU threads, RAM, GPUs and VRAM are available? Which time or cost limits are hard?",
        f"How much time must remain to {delivery}? Which branches need a guaranteed pilot?",
    ]


def _num(v, label, low=0, integer=False):
    if not memory.number(v) or v < low or (integer and type(v) is not int):
        raise ValueError(f"Invalid {label}")
    return v


def _id(key):
    if not isinstance(key, str) or not memory.TOKEN.fullmatch(key):
        raise ValueError("Use short nonempty identifiers without spaces")
    return key


def _only(obj, allowed):
    if not isinstance(obj, dict) or set(obj) - set(allowed):
        raise ValueError(
            "Unknown fields or invalid object. Check the allocation contract."
        )


def _resources(obj):
    for k in RESOURCES:
        _num(obj[k], k, int(k in ("threads", "ram_gib")), k in ("threads", "gpus"))
    if bool(obj["gpus"]) != bool(obj["vram_gib"]):
        raise ValueError("Specify GPU count and per-device VRAM together")


def _stamp(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Deadline requires an explicit UTC offset")
    return stamp.astimezone(timezone.utc)


def _paths(plan, items, prior):
    """Price complete evidence paths. The current head is the only runnable job."""
    paths = plan.get("protected_paths", [])
    if not isinstance(paths, list):
        raise ValueError("Provide a list of protected paths")
    jobs = {item["id"]: item for item in items}
    members = {}
    for path in paths:
        if not isinstance(path, list) or len(path) < 2:
            raise ValueError("Protect two or more successive jobs")
        for i, k in enumerate(path):
            if k not in jobs or k in members:
                raise ValueError("Unknown or repeated protected job")
            item = jobs[k]
            if i and (
                item["branch"] != jobs[path[0]]["branch"]
                or item.get("after_pilot") != path[i - 1]
                or item.get("required")
            ):
                raise ValueError(
                    "Chain one branch using after_pilot. Only pin its head."
                )
            if not i and ("after_win" in item or "after_pilot" in item):
                raise ValueError("Start a protected path with an independent job")
            if (
                i
                and k in prior
                and prior.get(path[i - 1], {}).get("status")
                not in ("completed", "measured")
            ):
                raise ValueError("A protected result needs a completed predecessor")
            members[k] = path[i:]
    return members


def _price(item):
    return item.get("path_seconds", item["seconds"])


def select(items, seconds):
    """Multiple-choice knapsack, one alternative per experiment branch in this wave."""
    groups = {}
    for item in items:
        groups.setdefault(item["branch"], []).append(item)
    fixed, free = [], []
    for group in groups.values():
        pins = [i for i in group if i.get("required")]
        if len(pins) > 1:
            raise ValueError("Pin at most one option per branch")
        if pins:
            fixed.extend(pins)
        else:
            free.append(group)
    room = seconds - sum(_price(i) for i in fixed)
    if room < 0:
        return None
    # Round up optional costs only, so large campaigns never overspend from binning.
    tick = 1 if len(free) <= 1 else max(1, ceil(room / 4096))
    states = {0: (0.0, 0, ())}
    for group in free:
        updated = states.copy()
        for item in group:
            charge = ceil(_price(item) / tick)
            for spent, (score, credit, ids) in states.items():
                key = spent + charge
                if key * tick <= room:
                    trial = (
                        score + item["utility"],
                        credit - _price(item),
                        ids + (item["id"],),
                    )
                    if trial > updated.get(key, (-1.0, 0, ())):
                        updated[key] = trial
        states = updated
    ids = set(max(states.values())[2])
    # Binning must not discard a single expensive alternative fitting exactly.
    if tick > 1:
        single = max(
            (i for group in free for i in group if _price(i) <= room),
            key=lambda i: (i["utility"], -_price(i)),
            default=None,
        )
        if single and single["utility"] > max(states.values())[0]:
            return fixed + [single]
    return fixed + [item for item in items if item["id"] in ids]


def _progress(previous, result, plan, history, now):
    if previous is None:
        if result is not None:
            raise ValueError("A result needs a pinned previous wave")
        return []
    if (
        previous["plan_sha256"] != memory.fingerprint(plan)
        or previous["history_sha256"] != history
    ):
        raise ValueError(
            "Changed inputs. Start a new version with the remaining budget."
        )
    if now < _stamp(previous["as_of"]):
        raise ValueError("Cannot rewind the campaign clock")
    if result is None:
        return previous["completed"]
    _only(result, ("id", "seconds", "status", "comparison", "wave"))
    if result.get("wave") != sha256(seal.encode(previous)).hexdigest():
        raise ValueError("Result does not belong to this wave")
    if not previous["queue"] or result["id"] != previous["queue"][0]["id"]:
        raise ValueError("Record the first scheduled attempt only")
    task = previous["queue"][0]
    _num(result["seconds"], "actual seconds", 1, True)
    if (
        result.get("status") in ("failed", "stopped", "completed")
        and "comparison" not in result
    ):
        return previous["completed"] + [dict(result, outcome="unknown")]
    if result.get("status") != "measured":
        raise ValueError(
            "Use failed, stopped, completed or measured with a paired comparison"
        )
    row = result["comparison"]
    outcome = memory.verdict(row)
    query = dict(plan["context"], baseline=task["baseline"])
    if (
        memory.context(query) != memory.context(row)
        or row["family"] != query["family"]
        or row["method"] != task["method"]
    ):
        raise ValueError("Unmatched pilot result")
    return previous["completed"] + [
        dict(result, outcome=("inconclusive", "win", "loss")[outcome])
    ]


def allocate(plan, rows, *, previous=None, result=None, now=None, screen=None):
    """Use only the first entry. Replan with actual costs after each attempt."""
    _only(
        plan,
        (
            "context",
            "deadline",
            "active_seconds",
            "reserve_seconds",
            "hosts",
            "candidates",
            "exclude",
            "mode",
            "branch_caps",
            "protected_paths",
            "history",
            "use_estimates",
        ),
    )
    ctx = plan["context"]
    memory.context(ctx)
    if not isinstance(ctx.get("family"), str) or not ctx["family"].strip():
        raise ValueError("Provide a target family")
    if type(plan.get("use_estimates", False)) is not bool:
        raise ValueError("use_estimates must be boolean")
    if plan.get("use_estimates") and plan.get("history") == "blind":
        raise ValueError("Blind planning cannot prioritize historical estimates")
    if plan.get("history", "bundled") not in ("bundled", "local", "blind"):
        raise ValueError("Choose bundled, local or blind history")
    if plan.get("history") == "blind" and rows:
        raise ValueError("Blind planning cannot read prior measurements")
    if not isinstance(plan.get("exclude", []), list):
        raise ValueError("Use a list of excluded families and reports")
    mode = plan.get("mode", "quality")
    if mode not in (*INTENSITIES, "quality", "manual"):
        raise ValueError("Unknown allocation objective")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("Clock needs a time zone")
    now = now.astimezone(timezone.utc)
    cap = _num(plan["active_seconds"], "active seconds", 1, True)
    reserve = _num(plan["reserve_seconds"], "delivery reserve", 1, True)
    deadline = _stamp(plan["deadline"]) if "deadline" in plan else None
    hosts = plan["hosts"]
    if not isinstance(hosts, dict) or not hosts:
        raise ValueError("Supply the available hosts")
    for host, limits in hosts.items():
        _id(host)
        _only(limits, RESOURCES)
        _resources(limits)
    caps = plan.get("branch_caps", {})
    if not isinstance(caps, dict):
        raise ValueError("Branch caps must be an object")
    for branch, v in caps.items():
        _num(v, _id(branch), 0, True)
    hist = memory.fingerprint(rows)
    done = _progress(previous, result, plan, hist, now)
    prior = {d["id"]: d for d in done}
    spent = sum(d["seconds"] for d in done)
    remaining = cap - spent
    if deadline:
        remaining = min(remaining, floor((deadline - now).total_seconds()))
    room = max(0, remaining - reserve)
    items = plan["candidates"]
    if not isinstance(items, list) or not 1 <= len(items) <= 256:
        raise ValueError("Supply 1 to 256 alternatives for one wave")
    branches = {_id(x["id"]): _id(x["branch"]) for x in items}
    if len(branches) != len(items) or set(caps) - set(branches.values()):
        raise ValueError("Duplicate candidate or unknown branch cap")
    paths = _paths(plan, items, prior)
    jobs = {i["id"]: i for i in items}
    db = odds.index(rows)
    available, skipped, unmet = [], {}, []
    report = None
    if screen is not None:
        from .fidelity import for_plan

        report = for_plan(plan, screen)
    if previous and previous.get("screen") and previous.get("screen") != report:
        raise ValueError(
            "Keep the pinned screen for this version or start a new one with the remaining budget"
        )
    if any("after_win" in x and "after_pilot" in x for x in items):
        raise ValueError("Choose one pilot transition")
    edges = {
        x["id"]: x[k] for x in items for k in ("after_win", "after_pilot") if k in x
    }
    for key in edges:
        path = set()
        while key in edges:
            if key in path or edges[key] not in branches:
                raise ValueError("Cyclic or missing pilot dependency")
            path.add(key)
            key = edges[key]
    for item in items:
        _only(item, FIELDS)
        _resources(item)
        if "runner" in item:
            runner = item["runner"]
            _only(runner, ("card_sha256", "data_sha256", "effort", "workers"))
            if runner["effort"] not in ("card", "fast", "quality") or item["gpus"]:
                raise ValueError("Bundled launch supports CPU Fast, Card or Quality")
            w = _num(runner["workers"], "workers", 1, True)
            if w > min(item["threads"], 3 if runner["effort"] == "quality" else 1):
                raise ValueError("Worker count exceeds the runner limit")
            for digest in (runner["card_sha256"], runner["data_sha256"]):
                if (
                    not isinstance(digest, str)
                    or len(digest) != 64
                    or set(digest) - set("0123456789abcdef")
                ):
                    raise ValueError("Pin the card and data with SHA256")
        key, branch = item["id"], item["branch"]
        _num(item["seconds"], "requested seconds", 1, True)
        required = item.get("required", False)
        if type(required) is not bool:
            raise ValueError("required must be boolean")
        if _id(item["host"]) not in hosts:
            raise ValueError("Unknown host")
        base = _id(item.get("baseline", ctx["baseline"]))
        method = _id(item["method"])
        upside = _num(item["upside"], "potential improvement")
        downside = _num(item.get("downside", 0), "potential loss")
        assumed = _num(item["prior_win"], "fallback win probability")
        if assumed > 1:
            raise ValueError("Probability outside [0,1]")
        if key in prior:
            continue
        if report and key in report["defer_ids"]:
            skipped[key] = "paused-by-screen"
            continue
        if "after_pilot" in item:
            pilot = item["after_pilot"]
            if pilot not in prior:
                skipped[key] = "awaiting-pilot"
                continue
            if prior[pilot]["status"] not in ("measured", "completed"):
                skipped[key] = "pilot-incomplete"
                continue
        parent = item.get("after_win")
        if parent is not None:
            if parent not in branches or parent == key:
                raise ValueError("Invalid pilot dependency")
            if prior.get(parent, {}).get("outcome") != "win":
                skipped[key] = (
                    "awaiting-positive-pilot"
                    if parent not in prior
                    else "pilot-not-positive"
                )
                continue
        # A poor development score is not a failure of the plumbing.
        # After commitment only an incomplete stage or hard limit can stop this path.
        tail = [jobs[k] for k in paths.get(key, [key])]
        price = sum(_num(t["seconds"], "stage", 1, True) for t in tail)
        if key in paths:
            required = required or "after_pilot" in item
            item = dict(item, required=required, path=paths[key], path_seconds=price)
        used = sum(d["seconds"] for d in done if branches[d["id"]] == branch)
        why = None
        if any(t[k] > hosts[t["host"]][k] for t in tail for k in RESOURCES):
            why = "host-capacity"
        elif price > room:
            why = "delivery-reserve"
        elif branch in caps and price + used > caps[branch]:
            why = "branch-cap"
        elif mode == "manual" and not required:
            why = "not-requested"
        if why:
            skipped[key] = why
            if required:
                unmet.append(key)
            continue
        evidence = odds.estimate(
            db, dict(ctx, baseline=base), method, plan.get("exclude", [])
        )
        p = evidence["probability"] if plan.get("use_estimates") else None
        win, loss = (p["win"], p["loss"]) if p else (assumed, 1 - assumed)
        utility = win * upside - loss * downside
        if not memory.number(utility):
            raise ValueError("Non-finite utility")
        available.append(
            dict(
                item,
                baseline=base,
                evidence=evidence,
                utility=utility,
                basis="development" if p else "assumption",
            )
        )
    if mode == "fast" and not any(i.get("required") for i in available):
        positive = [i for i in available if i["utility"] > 0]
        chosen = sorted(positive, key=lambda x: (_price(x), -x["utility"], x["id"]))[:1]
    else:
        chosen = None if unmet else select(available, room)
    if chosen is None or unmet:
        unmet = sorted(set(unmet) | {i["id"] for i in available if i.get("required")})
        chosen = []
    order = priority(mode, done, branches)
    chosen.sort(key=lambda i: (not i.get("required"), *order(i), i["id"]))
    if mode == "fast":
        chosen = chosen[:1]
    for i in available:
        if i not in chosen:
            skipped[i["id"]] = "deferred"
    cutoff = (
        deadline - timedelta(seconds=reserve)
        if deadline and remaining >= reserve
        else None
    )
    return dict(
        schema=1,
        **({"screen": report} if report is not None else {}),
        context=ctx,
        history=plan.get("history", "bundled"),
        mode=mode,
        plan_sha256=memory.fingerprint(plan),
        history_sha256=hist,
        as_of=now.isoformat(),
        completed=done,
        spent_seconds=spent,
        search_seconds=room,
        reserve_seconds=reserve,
        stop_search_at=cutoff.isoformat() if cutoff else None,
        remaining_seconds=max(0, remaining),
        planned_seconds=sum(_price(i) for i in chosen),
        status="resolve-required" if unmet else "ready" if chosen else "hold",
        unmet=unmet,
        queue=chosen,
        skipped=skipped,
        alternatives=available,
    )


def scenarios(plan, rows, hours, *, now=None, screen=None):
    """Hypothetical total allowances. No receipts, no authorization, same wall deadline."""
    now = now or datetime.now(timezone.utc)
    if not 1 <= len(hours) <= 12:
        raise ValueError("Compare 1 to 12 alternative active budgets")
    rows_out = []
    for h in hours:
        if _num(h, "hours", 0) > 1e12:
            raise ValueError("Invalid hour estimate")
        seconds = int(h * 3600)
        if seconds < 1:
            raise ValueError("Compare at least one active second")
        trial = allocate(
            dict(plan, active_seconds=seconds), rows, now=now, screen=screen
        )
        rows_out.append(
            dict(
                hours=h,
                available=trial["search_seconds"],
                status=trial["status"],
                proposed_seconds=trial["planned_seconds"],
                paths=[j.get("path", [j["id"]]) for j in trial["queue"]],
                unmet=trial["unmet"],
                skipped=trial["skipped"],
            )
        )
    return dict(
        hypothetical=True,
        authorized_seconds=plan["active_seconds"],
        deadline=plan.get("deadline"),
        reserve=plan["reserve_seconds"],
        scenarios=rows_out,
    )


def compare_modes(plan, rows, *, screen=None, now=None):
    """What-if views share one clock. They carry no runnable wave receipts."""
    now = now or datetime.now(timezone.utc)
    options = []
    for mode, description in INTENSITIES.items():
        proposal = allocate(dict(plan, mode=mode), rows, screen=screen, now=now)
        options.append(dict(mode=mode, purpose=description, status=proposal["status"],
                            queue=[j["id"] for j in proposal["queue"]],
                            unmet=proposal["unmet"], planned_seconds=proposal["planned_seconds"]))
    return dict(hypothetical=True, active_seconds=plan["active_seconds"],
                deadline=plan.get("deadline"), reserve_seconds=plan["reserve_seconds"],
                search_seconds=proposal["search_seconds"], options=options)


def bind(cmds):
    p = cmds.add_parser("allocate", help=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument(
        "--compare-hours",
        nargs="+",
        type=float,
        help="Compare hypothetical initial budgets without changing the plan",
    )
    p.add_argument("--compare-modes", action="store_true", help="Compare five initial queues on one budget")
    p.add_argument("--previous", type=Path)
    p.add_argument("--expect")
    p.add_argument("--result", type=Path)
    p.add_argument(
        "--screen", type=Path, help="Optional calibrated development race input"
    )
    p.add_argument("--screen-sha", help="SHA256 printed by auto fidelity")
    p.add_argument("--ledger", type=Path)
    p.add_argument("--head")


def main(a):
    plan = json.loads(a.plan.read_bytes())
    policy = plan.get("history", "bundled")
    if bool(a.ledger) != bool(a.head) or (a.ledger and policy == "blind"):
        raise ValueError("Pin a permitted local ledger with --ledger and --head")
    if bool(a.previous) != bool(a.expect):
        raise ValueError("Pin the previous wave with --previous and --expect")
    if bool(a.screen) != bool(a.screen_sha) or (a.screen and policy == "blind"):
        raise ValueError(
            "Pin a permitted fidelity input with --screen and --screen-sha"
        )
    rows = odds.corpus() if policy == "bundled" else []
    if a.ledger:
        rows.extend(memory.ledger(a.ledger, expected=a.head)[0])
    if a.compare_modes:
        if a.save or a.previous or a.result or a.compare_hours:
            raise ValueError("Compare only fresh modes without saving, resuming or varying budgets")
        view = compare_modes(plan, rows, screen=seal.load(a.screen, a.screen_sha) if a.screen else None)
        print(json.dumps(view, indent=2))
        return
    if a.compare_hours:
        if a.save or a.previous or a.result:
            raise ValueError(
                "Compare fresh scenarios only, without saving a runnable wave"
            )
        view = scenarios(
            plan,
            rows,
            a.compare_hours,
            screen=seal.load(a.screen, a.screen_sha) if a.screen else None,
        )
        print(json.dumps(view, indent=2))
        return
    report = allocate(
        plan,
        rows,
        screen=seal.load(a.screen, a.screen_sha) if a.screen else None,
        previous=seal.load(a.previous, a.expect) if a.previous else None,
        result=json.loads(a.result.read_bytes()) if a.result else None,
    )
    if a.save:
        ticket = seal.save(a.save, report)
        print(
            json.dumps(
                dict(
                    receipt=ticket,
                    status=report["status"],
                    next=report["queue"][:1],
                    unmet=report["unmet"],
                    search_seconds=report["search_seconds"],
                ),
                indent=2,
            )
        )
    else:
        print(json.dumps(report, indent=2))
