"""A local research run with a verifiable boundary between search and audit."""

from contextlib import contextmanager
import json
from pathlib import Path
from time import monotonic

from .. import fieldwork
from ..arena.budget import allocation, valid_limits
from . import book, market, sources
from .seal import encode, load, publish, save, sha, source

DOMAINS = dict(
    market="market",
    table="general",
    forecast="series",
    ranking="retrieval",
    text="text",
    image="vision",
    waveform="series",
)
POLICIES = ("adaptive", "strong", "uniform", "random")


def plan(card, data="ready", *, policy="adaptive", review=True, effort="card", fit_workers=1):
    """No network. Only a public topic should be reused outside this private directory."""
    if not isinstance(card, dict) or card.get("domain") not in DOMAINS or policy not in POLICIES:
        raise ValueError("Check domain and offline policy")
    domain = card["domain"]
    for field in ("goal", "unit", "known_at", "data_origin", "failure_cost", "family"):
        if not isinstance(card.get(field), str) or not card[field].strip():
            raise ValueError(f"Declare {field} in the run card")
    for key in ("exclude", "available", "unavailable"):
        values = card.get(key, [])
        if not isinstance(values, list) or not all(isinstance(s, str) and s.strip() for s in values):
            raise ValueError(f"{key} must list non-empty strings")
    if set(card.get("available", [])) & set(card.get("unavailable", [])):
        raise ValueError("Contradictory capabilities")
    if not all(
        isinstance(card.get("contract"), dict) and isinstance(card["contract"].get(k), str)
        for k in ("metric", "split")
    ):
        raise ValueError("Supply the metric and split")
    if (
        not valid_limits(card.get("seconds"), card.get("trials"))
        or not isinstance(card.get("contract"), dict)
    ):
        raise ValueError("Provide a contract and bounded search budget")
    if domain == "market":
        book.check(card["contract"])
        methods = market.menu(card.get("market_methods"))
        if policy != "adaptive" or card["trials"] != len(methods) - 1:
            raise ValueError("Match trials to the selected market rules and use the default policy")
        policy = "fixed"
    else:
        from ..arena.bundle import contract

        contract(card)
    spec = fieldwork.plan(card["goal"], data, DOMAINS[domain], mode="offline")
    spec.update(
        domain=domain,
        policy=policy,
        review=review,
        effort=allocation(card, policy, effort, fit_workers),
        data_review=sources.plan(card),
        unit=card["unit"],
        known_at=card["known_at"],
        family=card["family"],
        failure_cost=card["failure_cost"],
        contract=card["contract"],
        trials=card["trials"],
        seconds=card["seconds"],
        stages=[
            "check availability",
            "diagnose fit data",
            "test alternatives",
            "freeze predictions",
            "refit and verify",
            "open held-out scores",
            "report",
        ],
    )
    if domain == "forecast":
        spec["temporal_review"] = dict(
            question="Would changing history length change which ideas survive?",
            clock="Align each stream by availability. Keep series separate. Purge training labels across origins.",
            control="Compare same-hour seasonal lags and direct source values before crediting a filter.",
            optional=(
                "For a single regular pair with both levels known at decision time, try "
                "auto timecheck --pilot-only on a separate development prefix. Use --stress "
                "to check the controls. See TIMECHECK.md."
            ),
            fallback="Use the native rolling evaluator for panels, sparse events, delayed labels or other losses.",
        )
    if domain in ("table", "forecast"):
        spec["boost_review"] = dict(
            command="python -m rigorml auto boost-study dev.csv study.json",
            guide="benchmarks/system/auto/BOOST.md",
            scope="Optional development data only. Keep the task metric, split and final audit unchanged.",
            question=(
                "On a regular single series, compare level and seasonal residuals at the same origin. "
                "Check missing ticks and dominant days. Treat later observations as a separate decision."
                if domain == "forecast" else
                "Check unseen categories and sensitivity to coding order. For shifts in class rates, "
                "separate a new calibration rule from getting labels sooner."
            ),
            stop="Skip when the development split, data availability or loss cannot be matched.",
        )
    if domain == "market":
        spec["hypotheses"] = methods
        spec["required"] = list(book.REQUIRED)
    return spec


def leads(card, choice):
    from .reading import leads as retrieve

    return retrieve(card, choice)


def implementation():
    here = Path(__file__).parent
    return dict(
        core=source(),
        runner=sha(Path(__file__)),
        sources=sha(sources.__file__),
        report=sha(here / "report.py"),
        reading=sha(here / "reading.py"),
    )


def progress(root, stage, index=0):
    publish(root / "progress.json", encode(dict(stage=stage, session=index)))


def freeze(root, path, card, *, policy="adaptive", review=True, effort="card", fit_workers=1):
    spec = plan(card, policy=policy, review=review, effort=effort, fit_workers=fit_workers)
    spec["data_review"] = sources.plan(card, sources.names(path))
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    progress(root, "prepare")
    data = sha(path)
    code = implementation()
    spec_sha = save(root / "plan.json", spec)
    start = monotonic()
    if card["domain"] == "market":
        choice = market.freeze(
            root, path, card["contract"], lambda stage, i: progress(root, stage, i), start + card["seconds"], effort=effort,
            names=card.get("market_methods"),
        )
        rank = choice["development"]
        eligible = [
            k for k in choice["method_order"] if k != "flat" and rank[k]["actions"] >= card["contract"]["min_check_actions"]
        ]
        outcome = dict(
            selected=choice["selected"],
            check=rank[choice["selected"]]["net_bps"],
            supported=max(eligible, key=lambda k: rank[k]["net_bps"], default=None),
            detail=choice,
            actions=sha(root / "actions.npz"),
        )
    else:
        from ..arena import workflow

        progress(root, "search")
        ticket = workflow.freeze(root / "arena", path, card, policy=policy, effort=effort, fit_workers=fit_workers)
        detail = load(root / "arena/decision.json", ticket)
        if detail["over_budget"]:
            raise TimeoutError("Search over budget. Held-out scores remain closed.")
        d = detail["decision"]
        outcome = dict(selected=d["chosen"], check=d["check_score"], arena=ticket)
    seconds = monotonic() - start
    if data != sha(path) or implementation() != code:
        raise ValueError("Source or data changed during search")
    ticket = save(
        root / "choice.json",
        dict(
            schema="rigorml.auto/1",
            data=data,
            plan=spec_sha,
            card=card,
            source=code,
            effort=spec["effort"],
            seconds=seconds,
            **outcome,
        ),
    )
    progress(root, "frozen")
    return ticket


@contextmanager
def writer(root):
    lock = root / ".verifying"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ValueError("Another verification is in progress. Inspect .verifying after a crash.") from exc
    try:
        yield
    finally:
        lock.rmdir()


def verify(root, path, card, expect):
    from .report import render

    with writer(root):
        choice = load(root / "choice.json", expect)
        spec = load(root / "plan.json", choice["plan"])
        if (
            encode(card) != encode(choice["card"])
            or sha(path) != choice["data"]
            or implementation() != choice["source"]
        ):
            raise ValueError("Changed card, dataset or implementation")
        stamp = root / "complete.json"
        previous = None
        if stamp.exists():
            previous = json.loads(stamp.read_bytes())
            if previous["receipt"] != expect or any(
                sha(root / k) != previous[k] for k in ("summary.json", "report.md")
            ):
                raise ValueError("Changed report or summary")
        if not previous:
            progress(root, "replay")
        if card["domain"] == "market":
            if sha(root / "actions.npz") != choice["actions"]:
                raise ValueError("Changed frozen actions")
            c = card["contract"]
            replay = market.freeze(
                root, path, c, lambda *_: None, monotonic() + card["seconds"], replay=True, effort=spec["effort"]["mode"],
                names=card.get("market_methods"),
            )
            if encode(replay) != encode(choice["detail"]):
                raise ValueError("Market refit changed")
            if not previous:
                progress(root, "audit")
            audit = market.grade(root, path, c, replay)
            score = audit["scores"][choice["selected"]]["net_bps"]
        else:
            from ..arena import workflow

            audit = workflow.audit(root / "arena", path, choice["arena"])
            score = audit["scores"]["selected"]
        if sha(path) != choice["data"] or sha(root / "choice.json") != expect:
            raise ValueError("Data or choice changed during replay")
        if not previous:
            progress(root, "report")
        # A future catalog update cannot silently change the original report.
        if previous:
            refs = load(root / "summary.json", previous["summary.json"])["sources"]
        else:
            refs = leads(card, choice) if spec["review"] else []
        report = dict(
            receipt=expect,
            domain=card["domain"],
            metric=card["contract"]["metric"],
            seconds=choice["seconds"],
            selected=choice["selected"],
            check=choice["check"],
            score=score,
            sources=refs,
            data_review=spec["data_review"],
            audit=audit,
        )
        files = {"summary.json": encode(report), "report.md": render(root, card, choice, report).encode()}
        for name, buf in files.items():
            dest = root / name
            if dest.exists() and dest.read_bytes() != buf:
                raise ValueError("Replay differs from saved output")
            if not dest.exists():
                publish(dest, buf)
        if not previous:
            publish(stamp, encode(dict(receipt=expect, **{name: sha(root / name) for name in files})))
        progress(root, "complete")
        return report
