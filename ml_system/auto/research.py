"""Preserve an independent solver, collect context, compare revisions and close one audit."""

import json
from functools import wraps
import sqlite3
from . import lessons, memory
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import inquiry, open_search as engine, sources, strategies
from .seal import encode, load, save, sha


def serialized(fn):
    @wraps(fn)
    def run(root, *args, **kwargs):
        # Advisory process lock released even on a crash. Only one cooperating writer per project.
        try:
            db = sqlite3.connect(root / ".writer.sqlite", timeout=0)
            try:
                db.execute("BEGIN IMMEDIATE")
                return fn(root, *args, **kwargs)
            finally:
                db.close()
        except sqlite3.OperationalError as e:
            raise ValueError("Research folder is busy or unavailable") from e

    return run


def version():
    return dict(
        research=sha(__file__),
        lessons=sha(lessons.__file__),
        scheduling=sha(memory.__file__),
        inquiry=sha(inquiry.__file__),
        sources=sha(sources.__file__),
        lenses=sha(strategies.__file__),
        grader=engine.sources(),
    )


def start(
    root,
    data,
    card,
    control,
    *,
    mode="offline",
    topic=None,
    exclude=(),
    field=None,
    prior=(),
    registry=None,
    arm="active",
    order=(),
):
    if root.exists():
        raise ValueError("Use a new research directory")
    digest = sha(data)
    d = engine.design(data, card)
    if card["trials"] < 2:
        raise ValueError("Reserve at least two forecasts")
    name, _, source = engine.native(control, d)
    manifest = dict(
        schema="rigorml.research/1",
        card=card,
        data=digest,
        version=version(),
        control=name,
        native=source,
    )
    # Pin the independent proposal before reading any evidence.
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        folder = Path(tmp) / "run"
        folder.mkdir(mode=0o700)
        key = save(folder / "control.json", manifest)
        if (mode == "blind" and (prior or registry)) or (registry and prior):
            raise ValueError(
                "Blind mode excludes history. Use one memory mechanism at a time."
            )
        if arm != "active" and (mode != "offline" or field):
            raise ValueError(
                "Run paired scheduling trials offline without external readings"
            )
        priorities = (
            lessons.summarize(prior, card, [*card.get("exclude", []), *exclude], digest)
            if prior
            else []
        )
        context = inquiry.evidence(card, d, mode, topic, exclude, field)
        context["data_review"] = sources.plan(card, sources.names(data), mode=mode)
        context["advisory_history"] = priorities
        context["schedule"] = memory.schedule(
            card,
            d,
            context["fit"],
            digest,
            registry=registry,
            arm=arm,
            order=order,
            skip=exclude,
            priors=bool(prior),
        )
        if (
            sha(data) != digest
            or engine.native(control, d)[2] != source
            or manifest["version"] != version()
        ):
            raise ValueError("Inputs changed during discovery")
        token = save(folder / "plan.json", dict(native=key, context=context))
        folder.rename(root)
    return dict(
        receipt=token,
        control=name,
        mode=mode,
        experiments=context["experiments"],
        data_review=context["data_review"],
        schedule=context["schedule"],
        library=[r["id"] for r in context["library"]],
        lookups={k: v["status"] for k, v in context["leads"].items()},
    )


def read(root, data, expected):
    # Reconstruct the chain back from the externally retained receipt, never from a mutable HEAD.
    folders = sorted(root.glob("round-*"))
    history = []
    for i, folder in reversed(list(enumerate(folders, 1))):
        if folder.name != f"round-{i:06d}":
            raise ValueError("Missing or invalid round")
        r = load(folder / "summary.json", expected)
        choice = load(folder / "grader" / "choice.json", r["frozen"])
        if choice["forecasts"] != sha(folder / "grader" / "predictions.npz"):
            raise ValueError("Changed forecasts")
        history.append((folder, r, choice))
        expected = r["previous"]
    plan = load(root / "plan.json", expected)
    task = load(root / "control.json", plan["native"])
    if task["data"] != sha(data) or task["version"] != version():
        raise ValueError("Changed inputs or evaluator")
    return task, plan["context"], history[::-1]


@serialized
def develop(root, data, expected, entries, ideas, *, field=None, topic=None):
    task, ctx, history = read(root, data, expected)
    if (root / "final.json").exists() or any(
        (folder / "grader" / "audit.json").exists() for folder, _, _ in history
    ):
        raise ValueError("Audit already opened. This family is now development data.")
    card = task["card"]
    name = task["control"]
    known = history[-1][2]["external"] if history else {name: task["native"]}
    previous = history[-1][1]["ideas"] if history else {}
    names = {entry[0] for entry in entries}
    if (
        not set(known) <= names
        or not isinstance(ideas, dict)
        or not ideas
        or set(ideas) != names - {name}
    ):
        raise ValueError(
            "Resubmit all original entries and one proposal per challenger"
        )
    if any(ideas[k] != v for k, v in previous.items()) or not names - set(known):
        raise ValueError("Keep earlier proposals and add at least one new forecast")
    permitted = {r["id"] for r in ctx["library"] + ctx["readings"]}
    if topic and ctx["mode"] != "open":
        raise ValueError("Query requires an open study")
    review = inquiry.review(field, ctx["mode"], ctx.get("exclude", [])) if field else {}
    for previous_round in [item[1] for item in history] + [dict(review=review)]:
        permitted.update(r["id"] for r in previous_round["review"].get("readings", []))
    for k, item in ideas.items():
        if not isinstance(item, dict) or not all(
            isinstance(item.get(s), str) and item[s].strip()
            for s in ["strategy", "change", "reject"]
        ):
            raise ValueError("Provide a strategy, change and refutation test")
        ids = item.get("sources", [])
        if not isinstance(ids, list) or not all(
            isinstance(s, str) and s in permitted for s in ids
        ):
            raise ValueError(
                "Unknown evidence. Register a reading or use an original proposal"
            )
        if (
            history
            and k not in previous
            and not str(item.get("response") or "").strip()
        ):
            raise ValueError("Describe the previous development failure or opportunity")
    # New rounds compete against the full pool, with all earlier methods and corrections intact.
    dest = root / f"round-{len(history) + 1:06d}"
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "round"
        folder.mkdir(mode=0o700)
        key = engine.freeze(folder / "grader", data, card, entries, name, False)
        choice = load(folder / "grader" / "choice.json", key)
        if (
            any(choice["external"][k] != v for k, v in known.items())
            or task["data"] != choice["data"]
        ):
            raise ValueError(
                "Changed independent solution, inputs or previous forecast"
            )
        d = engine.design(data, card)
        winner = choice["selected"]
        with np.load(folder / "grader" / "predictions.npz", allow_pickle=False) as bank:
            feedback = inquiry.errors(d, card, bank, winner)
            feedback["data_review"] = sources.plan(
                card, sources.names(data), mode=ctx["mode"], error=feedback
            )
        if sha(data) != task["data"] or (root / "final.json").exists():
            raise ValueError("Changed input or closed study")
        item = dict(
            review=review,
            follow_up=dict(public_query=topic, leads=inquiry.lookup(topic))
            if topic
            else None,
            previous=expected,
            frozen=key,
            ideas=ideas,
            errors=feedback,
            selected=winner,
            check=choice["check"],
            remaining=card["trials"] - len(names),
        )
        ticket = save(folder / "summary.json", item)
        folder.rename(dest)
    return dict(receipt=ticket, **item)


@serialized
def audit(root, data, expected, entries):
    task, ctx, history = read(root, data, expected)
    if ctx["schedule"]["arm"] != "active":
        raise ValueError("Use memory lock and memory judge for the complete comparison")
    if not history:
        raise ValueError("Freeze at least one challenge first")
    folder, row, choice = history[-1]
    result = engine.audit(folder / "grader", data, row["frozen"], entries)
    if (root / f"round-{len(history) + 1:06d}").exists():
        raise ValueError("Concurrent revision. Treat this family as development only.")
    with np.load(folder / "grader" / "predictions.npz", allow_pickle=False) as bank:
        diagnostic = inquiry.safeguards(
            engine.design(data, task["card"]),
            task["card"],
            bank,
            result["selected"],
            result["control"],
        )
    if (
        sha(data) != task["data"]
        or sha(folder / "grader" / "predictions.npz") != choice["forecasts"]
    ):
        raise ValueError("Changed inputs during diagnosis")
    report = dict(
        schema="rigorml.research.audit/1",
        diagnostic=diagnostic,
        schedule=ctx["schedule"],
        receipt=expected,
        rounds=len(history),
        domain=task["card"]["domain"],
        mode=ctx["mode"],
        audit=result,
        ideas=row["ideas"],
        check=row["check"],
        data=task["data"],
        warning="Only the frozen choice is primary. Additional tests and adaptive reuse of development data are exploratory.",
    )
    path = root / "final.json"
    if path.exists():
        if path.read_bytes() != encode(report):
            raise ValueError("Changed final report")
    else:
        save(path, report)
    return dict(
        report=sha(path),
        selected=result["selected"],
        control=result["control"],
        scores=result["scores"],
        comparison=result["comparisons"][0],
    )


def bind(cmds):
    t = cmds.add_parser(
        "research", help="Pin native forecasts, gather evidence, iterate and audit"
    )
    s = t.add_subparsers(dest="step", required=True)
    for step in ("start", "develop", "audit"):
        p = s.add_parser(step)
        p.add_argument("root", type=Path)
        p.add_argument("data", type=Path)
        if step == "start":
            p.add_argument("card", type=Path)
            p.add_argument(
                "--control", nargs=3, required=True, metavar=("NAME", "CODE", "CSV")
            )
            p.add_argument(
                "--mode", choices=("offline", "open", "blind"), default="offline"
            )
            p.add_argument(
                "--public-query",
                help="Send only these public search terms to Crossref and GitHub",
            )
            p.add_argument(
                "--prior",
                nargs=2,
                action="append",
                default=[],
                metavar=("FINAL_JSON", "REPORT_HASH"),
            )
            p.add_argument("--memory", nargs=2, metavar=("REGISTRY", "RECEIPT"))
            p.add_argument(
                "--arm", choices=("active", "reference", "candidate"), default="active"
            )
            p.add_argument(
                "--order", nargs="+", help="Preferred independent order of strategy IDs"
            )
            p.add_argument("--field", nargs=2, metavar=("READINGS", "RECEIPT"))
            p.add_argument("--exclude", action="append", default=[])
        else:
            p.add_argument(
                "--entry",
                nargs=3,
                action="append",
                required=True,
                metavar=("NAME", "CODE", "CSV"),
            )
            p.add_argument("--expect", required=True)
            if step == "develop":
                p.add_argument("--ideas", type=Path, required=True)
                p.add_argument("--field", nargs=2, metavar=("READINGS", "RECEIPT"))
                p.add_argument(
                    "--public-query",
                    help="Optional public follow-up search in open mode",
                )


def main(a):
    if a.step == "start":
        field = (Path(a.field[0]), a.field[1]) if a.field else None
        result = start(
            a.root,
            a.data,
            json.loads(a.card.read_bytes()),
            a.control,
            mode=a.mode,
            topic=a.public_query,
            exclude=a.exclude,
            field=field,
            prior=a.prior,
            registry=a.memory,
            arm=a.arm,
            order=a.order or (),
        )
    elif a.step == "develop":
        field = (Path(a.field[0]), a.field[1]) if a.field else None
        result = develop(
            a.root,
            a.data,
            a.expect,
            a.entry,
            json.loads(a.ideas.read_bytes()),
            field=field,
            topic=a.public_query,
        )
    else:
        result = audit(a.root, a.data, a.expect, a.entry)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
