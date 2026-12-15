"""Opt-in strategy ordering. Only paired, registered studies can change the active order."""

import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from ..semantic_catalog import exclusion_keys
from .seal import encode, load, sha


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def scope(card):
    return [card["domain"], card["contract"]["metric"], card["contract"]["split"]]


def profile(d, stats):
    """Distances use only predictors and class frequencies from the training view."""
    return [
        math.log(stats["fit_rows"]),
        math.log(stats["columns"]),
        math.log(d.width),
        stats["missing_fraction"],
        stats["numeric"] / stats["columns"],
        stats.get("effective_rank", 0) / max(1, stats["numeric"]),
        stats.get("smallest_class_fraction", 0),
    ]


def fingerprint(d):
    # Also catches row shuffles and relabeling of an identical predictor matrix.
    return hashlib.sha256(np.sort(d.signature.astype("<u8")).tobytes()).hexdigest()


def lineage(family, dataset, predictors):
    aliases = exclusion_keys([family])
    if not aliases:
        raise ValueError("Missing family identifier")
    return {"family/" + k for k in aliases} | {
        "data/" + dataset,
        "features/" + predictors,
    }


def signs(report):
    audit = report["audit"]
    k = audit["selected"]
    if k == audit["control"]:
        return None, 0
    pair = audit["comparisons"][0]
    if pair["candidate"] != k or pair["control"] != audit["control"]:
        raise ValueError("Primary contrast changed")
    bounds = pair["ci95"]
    if bounds is None:
        change = 0
    else:
        if (
            len(bounds) != 2
            or not all(math.isfinite(v) for v in bounds)
            or bounds[0] > bounds[1]
        ):
            raise ValueError("Invalid uncertainty interval")
        change = int(bounds[0] > 0) - int(bounds[1] < 0)
    return report["ideas"][k]["strategy"], change


def policy(reports, local=True):
    history, seen = [], set()
    target = None
    for path, token in reports:
        r = load(Path(path), token)
        if r.get("schema") != "rigorml.research.audit/1" or "schedule" not in r:
            raise ValueError("Use a completed research audit with a fit profile")
        m, a = r["schedule"], r["audit"]
        if (
            r.get("mode") != "blind"
            or m["arm"] != "active"
            or m["registry"] is not None
            or m["priors"]
        ):
            raise ValueError("Start with independent, unassisted audits")
        if m["scope"][:2] != [r["domain"], a["metric"]] or target not in (
            None,
            m["scope"],
        ):
            raise ValueError("Use one domain, metric and split type")
        target = m["scope"]
        ids = lineage(a["family"], r["data"], m["predictors"])
        if ids & seen:
            raise ValueError("Duplicate or related history")
        seen.update(ids)
        strategy, vote = signs(r)
        history.append(
            dict(
                family=a["family"],
                profile=m["profile"],
                strategy=strategy,
                vote=vote,
                receipt=token,
            )
        )
    if not history:
        raise ValueError("No previous audits")
    return dict(
        scope=target,
        exclusions=sorted(seen),
        neighbors=5 if local else None,
        history=sorted(history, key=lambda x: x["family"]),
    )


def rank(rule, stats, order):
    if (
        not order
        or not all(isinstance(s, str) and s.strip() == s and s for s in order)
        or len(order) != len(set(order))
    ):
        raise ValueError(
            "Specify distinct strategies in the preferred independent order"
        )
    distances = []
    for row in rule["history"]:
        distance = sum(abs(a - b) for a, b in zip(row["profile"], stats, strict=True))
        if not math.isfinite(distance):
            raise ValueError("Invalid task profile")
        distances.append((distance, row["family"], row))
    chosen = sorted(distances, key=lambda x: x[:2])[: rule["neighbors"]]
    priorities = {}
    for k in order:
        votes = [r["vote"] for _, _, r in chosen if r["strategy"] == k and r["vote"]]
        priorities[k] = sum(votes) / (2 + len(votes))
    return dict(
        order=sorted(order, key=lambda k: -priorities[k]),
        priority=priorities,
        neighbors=[
            dict(family=name, distance=d, vote=r["vote"], strategy=r["strategy"])
            for d, name, r in chosen
        ],
    )


def initial():
    return dict(history=[], exclusions=[], scope=None, neighbors=None)


def version(rule):
    return digest(rule)


def _events(db, expected):
    head = None
    state = None
    for n, (i, body) in enumerate(
        db.execute("SELECT id, body FROM events ORDER BY id"), 1
    ):
        obj = json.loads(body)
        if n != i or obj["previous"] != head:
            raise ValueError("Broken policy history")
        head = digest(obj)
        state = obj["state"]
    if expected != head or (state and not expected):
        raise ValueError("Stale or changed memory receipt")
    return state


def status(state, head):
    pending = state["pending"]
    return dict(
        receipt=head,
        active=version(state["active"]),
        fallback=version(state["fallback"]) if state["fallback"] else None,
        pending=pending
        and dict(
            phase=pending["phase"],
            locked=bool(pending["rounds"]),
            cases=len(pending["cases"]),
        ),
        last=state["last"],
    )


def store(root, expected, update=None):
    path = root / "policies.sqlite"
    if expected is None:
        if update is None:
            raise ValueError("Missing receipt")
        root.mkdir(parents=True, mode=0o700, exist_ok=False)
    elif not path.is_file() or not expected:
        raise ValueError("Missing registry or receipt")
    db = sqlite3.connect(path, timeout=5)
    try:
        if update:
            db.execute("BEGIN IMMEDIATE")
        if expected is None:
            db.execute(
                "CREATE TABLE events (id INTEGER PRIMARY KEY, body BLOB NOT NULL)"
            )
        state = _events(db, expected)
        if not update:
            return state
        new = update(state)
        event = dict(previous=expected, state=new)
        db.execute("INSERT INTO events(body) VALUES (?)", (encode(event),))
        db.commit()
        return status(new, digest(event))
    finally:
        db.close()


def init(root):
    return store(
        root,
        None,
        lambda _: dict(
            active=initial(),
            fallback=None,
            used=[],
            pending=None,
            last=dict(action="init"),
        ),
    )


def stage(root, expected, cases, order, reports=(), *, local=True, monitor=False):
    """Cases bind input bytes and task specs. Only the selected method order can differ."""

    def edit(state):
        if state["pending"] or not isinstance(cases, list) or len(cases) < 6:
            raise ValueError("Need a free registry and at least six independent cases")
        if state["active"]["history"] and list(order) != state["approved_order"]:
            raise ValueError(
                "Keep the original independent order while comparing active policies"
            )
        if monitor:
            if reports or not state["fallback"]:
                raise ValueError(
                    "Monitoring requires an activated version and its fallback"
                )
            ref, candidate = state["fallback"], state["active"]
        else:
            ref, candidate = state["active"], policy(reports, local)
            if version(ref) == version(candidate):
                raise ValueError("Unchanged strategy policy")
            if set(state["used"]) & set(candidate["exclusions"]):
                raise ValueError("Keep previous evaluation families out of learning")
        rank(initial(), [], order)
        seen = (
            set(state["used"]) | set(ref["exclusions"]) | set(candidate["exclusions"])
        )
        registered = {}
        for case in cases:
            card = case["card"]
            ids = lineage(card["family"], case["data"], case["predictors"])
            if (
                ids & seen
                or scope(card) != candidate["scope"]
                or ref["scope"] not in (None, scope(card))
            ):
                raise ValueError("Cross-family overlap or incompatible scope")
            if not 2 <= card["trials"] <= len(order):
                raise ValueError(
                    "Include the control and leave at least one untried strategy"
                )
            seen.update(ids)
            registered[card["family"]] = dict(
                card=digest(card), data=case["data"], predictors=case["predictors"]
            )
        phase = "monitor" if monitor else "challenge"
        state["pending"] = dict(
            phase=phase,
            cases=registered,
            order=order,
            reference=ref,
            candidate=candidate,
            rounds=None,
            evaluator=sha(__file__),
        )
        state["last"] = dict(action=phase)
        return state

    return store(root, expected, edit)


def schedule(
    card,
    d,
    stats,
    data,
    *,
    registry=None,
    arm="active",
    order=(),
    skip=(),
    priors=False,
):
    features = fingerprint(d)
    rule, ticket = initial(), None
    if registry:
        ids = lineage(card["family"], data, features)
        ids.update(
            "family/" + k for k in exclusion_keys([*skip, *card.get("exclude", [])])
        )
        root, ticket = registry
        state = store(Path(root), ticket)
        if arm == "active":
            rule = state["active"]
            if rule["history"] and list(order) != state["approved_order"]:
                raise ValueError(
                    "This independent order has not been evaluated. Omit the registry to try it."
                )

            reserved = set(state["used"])
            if state["pending"]:
                reserved.update(_panel_ids(state["pending"]))
            if ids & reserved:
                raise ValueError("This family already informed a policy decision")
        else:
            pending = state["pending"]
            details = dict(card=digest(card), data=data, predictors=features)
            if (
                arm not in ("reference", "candidate")
                or not pending
                or pending["rounds"]
                or pending["evaluator"] != sha(__file__)
                or details != pending["cases"].get(card["family"])
            ):
                raise ValueError("Unregistered, closed or changed policy trial")
            rule = pending[arm]
            if order and list(order) != pending["order"]:
                raise ValueError("Independent strategy order changed")
            order = pending["order"]
        if ids & set(rule["exclusions"]) or rule["scope"] not in (None, scope(card)):
            raise ValueError("History overlaps this case or differs in scope")
    elif arm != "active":
        raise ValueError("A policy comparison requires a registry")
    info = profile(d, stats)
    plan = rank(rule, info, order) if order else None
    if registry and plan is None:
        raise ValueError("Specify your independent strategy order")
    return dict(
        arm=arm,
        registry=ticket,
        version=version(rule),
        scope=scope(card),
        profile=info,
        predictors=features,
        priors=priors,
        plan=plan,
        try_first=plan["order"][: card["trials"] - 1] if plan else [],
    )


def case(data, card):
    from .open_search import design

    return dict(data=sha(data), card=card, predictors=fingerprint(design(data, card)))


def _inspect(study, data, ticket, pending, registry):
    from . import research

    task, ctx, history = research.read(study, data, ticket)
    if (
        not history
        or (study / "final.json").exists()
        or any((folder / "grader/audit.json").exists() for folder, _, _ in history)
    ):
        raise ValueError("Only unopened, developed research studies are eligible")
    card = task["card"]
    family = card["family"]
    m = ctx["schedule"]
    arm = m["arm"]
    folder, summary, choice = history[-1]
    declared = pending["cases"].get(family)
    if (
        arm not in ("reference", "candidate")
        or not declared
        or m["registry"] != registry
        or m["version"] != version(pending[arm])
        or declared
        != dict(card=digest(card), data=task["data"], predictors=m["predictors"])
        or choice["data"] != task["data"]
        or choice["card"] != card
        or choice["external"][choice["control"]] != task["native"]
        or choice["selected"] != summary["selected"]
    ):
        raise ValueError("Unexpected policy trial")
    menu = {v["strategy"]: name for name, v in summary["ideas"].items()}
    if (
        len(menu) != len(summary["ideas"])
        or len(menu) != card["trials"] - 1
        or set(menu) != set(m["try_first"])
    ):
        raise ValueError("Comparison must spend exactly the scheduled strategy slots")
    return family, arm, m, folder, choice, menu


def lock(root, expected, studies):
    """Seal both arms of every family before any family can be graded."""

    def edit(state):
        pending = state["pending"]
        if not pending or pending["rounds"] or pending["evaluator"] != sha(__file__):
            raise ValueError("No matching open trial")
        rounds = {k: {} for k in pending["cases"]}
        shared = {}
        for study, data, ticket in studies:
            k, arm, m, _, choice, menu = _inspect(
                Path(study), Path(data), ticket, pending, expected
            )
            if arm in rounds[k]:
                raise ValueError("Duplicate arm")
            control = choice["control"]
            common = shared.setdefault(k, {})
            for strategy, key in [(None, control), *menu.items()]:
                source = choice["external"][key]
                if common.setdefault(strategy, source) != source:
                    raise ValueError(
                        "Shared strategies must have identical code and predictions"
                    )
            rounds[k][arm] = ticket
        if not all(set(row) == {"reference", "candidate"} for row in rounds.values()):
            raise ValueError("Missing trial arm")
        pending.update(rounds=rounds, registry=expected)
        state["last"] = dict(action="sealed", families=len(rounds))
        return state

    return store(root, expected, edit)


def contrast(pairs, higher=False):
    """Bound each family's contribution. Positive favors the second strategy."""
    if len(pairs) < 6:
        raise ValueError("At least six families are required")
    diff = []
    for left, right in pairs:
        if not all(math.isfinite(x) and x >= 0 for x in (left, right)):
            raise ValueError("Expected finite nonnegative scores")
        diff.append(
            (right - left if higher else left - right) / (max(left, right) or 1)
        )
    rng = np.random.default_rng(42)
    samples = np.concatenate(
        [rng.choice(diff, (100, len(diff))).mean(1) for _ in range(100)]
    )
    return dict(
        families=len(diff),
        mean=float(np.mean(diff)),
        interval=np.quantile(samples, [0.025, 0.975]).tolist(),
        wins=sum(x > 0 for x in diff),
        ties=diff.count(0),
        losses=sum(x < 0 for x in diff),
    )


def _panel_ids(trial):
    used = set()
    for family, spec in trial["cases"].items():
        used.update(lineage(family, spec["data"], spec["predictors"]))
    return used


def abort(root, expected, reason):
    """Quarantine an incomplete panel. No score or change to the active policy."""

    def edit(state):
        trial = state["pending"]
        if not trial or not isinstance(reason, str) or not reason.strip():
            raise ValueError("Need a pending trial and a reason")
        state.update(
            used=sorted(set(state["used"]) | _panel_ids(trial)),
            pending=None,
            last=dict(action="abort", phase=trial["phase"], reason=reason),
        )
        return state

    return store(root, expected, edit)


def resolve(state, scores):
    trial = state["pending"]
    pairs = [
        (r["reference"]["score"], r["candidate"]["score"]) for r in scores.values()
    ]
    metric = trial["candidate"]["scope"][1]
    if metric not in ("log_loss", "brier", "accuracy", "rmse", "mae", "ndcg10"):
        raise ValueError("Unsupported policy metric")
    summary = contrast(
        pairs,
        higher=metric in ("accuracy", "ndcg10"),
    )
    low, high = summary["interval"]
    action = "keep"
    if trial["phase"] == "challenge" and low > 0:
        state.update(
            active=trial["candidate"],
            fallback=trial["reference"],
            approved_order=trial["order"],
        )
        action = "activate"
    elif trial["phase"] == "monitor" and high < 0:
        state.update(active=trial["reference"], fallback=None)
        action = "rollback"
    used = set(state["used"]) | _panel_ids(trial)
    state.update(
        used=sorted(used),
        pending=None,
        last=dict(
            action=action, phase=trial["phase"], comparison=summary, scores=scores
        ),
    )
    return state


def judge(root, expected, studies):
    """The trusted evaluator scores sealed forecasts, ignoring candidate-supplied metrics."""
    from . import open_search
    from ..arena.discovery import masked, value
    from ..arena.models import evaluate

    def edit(state):
        pending = state["pending"]
        if (
            not pending
            or not pending["rounds"]
            or pending["evaluator"] != sha(__file__)
        ):
            raise ValueError("Seal the entire comparison before grading")
        refs = {
            ticket for pair in pending["rounds"].values() for ticket in pair.values()
        }
        if len(studies) != len(refs) or {t for _, _, t in studies} != refs:
            raise ValueError("Supply the exact sealed set of rounds")
        scores = {k: {} for k in pending["cases"]}
        for study, data, ticket in studies:
            family, arm, m, folder, choice, menu = _inspect(
                Path(study), Path(data), ticket, pending, pending["registry"]
            )
            if pending["rounds"][family][arm] != ticket:
                raise ValueError("Unexpected assignment")
            card = choice["card"]
            d = open_search.design(Path(data), card)
            path = folder / "grader/predictions.npz"
            with np.load(path, allow_pickle=False) as bundle:
                bank = {k: bundle[k] for k in bundle.files}
            if sha(data) != choice["data"] or sha(path) != choice["forecasts"]:
                raise ValueError("Changed input during scoring")
            n = len(d.check)
            replay = open_search.select(
                masked(d, d.check),
                card,
                {k: p[:n] for k, p in bank.items()},
                choice["control"],
            )
            selected = replay["selected"]
            if selected != choice["selected"]:
                raise ValueError("Selection could not be reproduced")
            loss = evaluate(d, card["domain"], d.audit, bank[selected][n:])
            scores[family][arm] = dict(
                selected=selected,
                strategies=m["try_first"],
                score=value(d, card["domain"], loss),
                forecast=choice["external"][selected]["forecast"],
                round=ticket,
            )
        return resolve(state, scores)

    return store(root, expected, edit)


def bind(cmds):
    cli = cmds.add_parser(
        "memory", help="Compare and roll back strategy schedules on new families"
    )
    steps = cli.add_subparsers(dest="step", required=True)
    for name in ("init", "status", "stage", "monitor", "lock", "judge", "abort"):
        p = steps.add_parser(name)
        p.add_argument("root", type=Path)
        if name != "init":
            p.add_argument("--expect", required=True)
        if name in ("stage", "monitor"):
            p.add_argument(
                "--case",
                nargs=2,
                action="append",
                required=True,
                metavar=("CSV", "CARD"),
            )
            p.add_argument("--order", nargs="+", required=True)
        if name == "stage":
            p.add_argument(
                "--prior",
                nargs=2,
                action="append",
                required=True,
                metavar=("AUDIT", "HASH"),
            )
            p.add_argument("--global-history", action="store_true")
        if name == "abort":
            p.add_argument("--reason", required=True)
        if name in ("lock", "judge"):
            p.add_argument(
                "--study",
                nargs=3,
                action="append",
                required=True,
                metavar=("DIRECTORY", "CSV", "ROUND_HASH"),
            )


def main(args):
    if args.step == "init":
        result = init(args.root)
    elif args.step == "abort":
        result = abort(args.root, args.expect, args.reason)
    elif args.step == "status":
        result = status(store(args.root, args.expect), args.expect)
    elif args.step in ("stage", "monitor"):
        cases = [
            case(Path(data), json.loads(Path(path).read_bytes()))
            for data, path in args.case
        ]
        result = stage(
            args.root,
            args.expect,
            cases,
            args.order,
            getattr(args, "prior", ()),
            local=not getattr(args, "global_history", False),
            monitor=args.step == "monitor",
        )
    else:
        op = lock if args.step == "lock" else judge
        result = op(args.root, args.expect, args.study)
    print(json.dumps(result, indent=2, allow_nan=False))
