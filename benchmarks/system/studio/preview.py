"""Build the offline Studio tour from the public, sanitized recording only."""

import argparse
import json
from pathlib import Path
from .review import HERE, digest, summary
from ml_system.methods import cards


def recording():
    saved = json.loads((HERE / "session.json").read_bytes())
    if (
        not saved.get("recorded")
        or saved.get("control") is not None
        or any("processes" in j for j in saved["jobs"])
    ):
        raise ValueError("Expected the public recording")
    saved["plan"] = example_plan()
    return saved


def example_plan():
    """A synthetic teaching example. It never consults a workstation or its ledger."""
    from ml_system.auto.sequence import Plan
    from ml_system.auto.tracker import snapshot

    plan = Plan(
        [
            dict(id=i, area=a, check=c)
            for i, a, c in [
                ("01", "Study design", "Group assets by week and purge overlapping horizons"),
                ("02", "Study design", "Lock a native control and a scoring rule"),
                ("03", "Mechanisms", "Compare weekly risk against a multiscale forecast"),
                ("04", "Mechanisms", "Measure errors outside the historical risk range"),
                ("05", "Replication", "Collect a later vintage with receipt timestamps"),
                ("06", "Replication", "Repeat under a delayed data feed"),
                ("07", "Final review", "Verify the frozen model on unseen weeks"),
            ]
        ]
    )
    plan.apply(
        dict(patch=dict(budget_minutes=120, requires={"07": ["03", "04", "05", "06"]}), note="example"), 1
    )
    for n, (k, status, minutes) in enumerate(
        [("01", "passed", 9), ("02", "passed", 12), ("05", "blocked", 5), ("03", "progress", 17)], 2
    ):
        plan.apply(
            dict(
                id=k,
                status="active" if status == "progress" else status,
                note="example",
                evidence=[dict(sha256=k)] if status != "blocked" else [],
                trial=dict(
                    version="example",
                    minutes=minutes,
                    outcome=status,
                    next_test="Test whether downside variation improves the multiscale volatility forecast",
                ),
            ),
            n,
        )
    data = snapshot(dict(receipt="example", events=5, **plan.report(lambda e: True)))
    data.update(verified_at=None)
    return data


def studies():
    from .budget import report
    from ..auto.review import chart

    participation = json.loads((HERE / "participation.json").read_bytes())
    if digest(participation["choice"]) != participation["seal"]:
        raise ValueError("Participation development receipt mismatch")
    from ..auto.portfolio_review import comparison
    from ..auto.research_review import show

    return dict(
        selectors=comparison(),
        evidence=show(),
        panel=summary(json.loads((HERE / "rounds.json").read_bytes())),
        weeks=json.loads((HERE / "results.json").read_bytes()),
        budget=report(json.loads((HERE / "budget.json").read_bytes())),
        participation=participation,
        depth=chart(),
    )


def catalogue():
    from ml_system.idea_sources import records
    import urllib.parse

    for row in records():
        url = str(row.get("source", ""))
        if row["kind"]=="measurement" and url.startswith("benchmarks/system/"):
            url="https://github.com/moti4k/RigorML/blob/main/"+url
        if urllib.parse.urlsplit(url).scheme != "https":
            url = ""
        yield dict(
            id=row["id"],
            kind=row["kind"],
            title=row["title"],
            domain=row["stage"],
            mechanism=row["text"],
            control=row["test"],
            tags=row["method"],
            evidence=row["scope"],
            caution=row.get("caution", False),
            url=url,
        )


def render(include_index=False):
    ui = HERE.parents[2] / "ml_system/studio"
    state = recording()
    results = studies()
    data = json.dumps(
        dict(
            state=state,
            results=results,
            methods=cards(),
            catalogue=list(catalogue()) if include_index else None,
        ),
        allow_nan=False,
    ).replace("<", r"\u003c")
    html = (ui / "index.html").read_text(encoding="utf-8")
    style = (ui / "ui.css").read_text(encoding="utf-8")
    scripts = ["charts.js", "inspector.js", "research.js", "study.js", "optics.js", "ui.js"]
    js = "\n".join((ui / file).read_text(encoding="utf-8") for file in scripts)
    for file in scripts:
        html = html.replace(f'<script defer src="/{file}"></script>', "")
    policy = """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'">"""
    return (
        html.replace("<title>", policy + "<title>")
        .replace('<link rel="stylesheet" href="/ui.css">', f"<style>{style}</style>")
        .replace(
            "</body>",
            f'<script type="application/json" id="recording">{data}</script><script>{js}</script></body>',
        )
    )


def render_relief():
    """Single-file Relief viewer. Embed only the public replay and its example plan."""
    root = HERE.parents[2] / "ml_system/studio"
    html = (root / "relief.html").read_text(encoding="utf-8")
    style = (root / "relief.css").read_text(encoding="utf-8")
    data = json.dumps(recording(), allow_nan=False).replace("<", r"\u003c")
    scripts = []
    for script in ("charts.js", "inspector.js", "optics.js", "relief.js"):
        scripts.append((root / script).read_text(encoding="utf-8"))
        html = html.replace(f'<script defer src="/{script}"></script>', "")
    policy = """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">"""
    js = "\n".join(scripts)
    return (
        html.replace("<title>", policy + "<title>")
        .replace('<link rel="stylesheet" href="/relief.css">', f"<style>{style}</style>")
        .replace(
            "</body>",
            f'<script type="application/json" id="session">{data}</script><script>{js}</script></body>',
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--index", action="store_true", help="Include the extended evidence catalogue")
    cli.add_argument("--relief", action="store_true", help="Export the standalone optics and session viewer")
    args = cli.parse_args()
    if args.index and args.relief:
        cli.error("--index is only available in the full Studio tour")
    args.out.write_bytes((render_relief() if args.relief else render(args.index)).encode("utf-8"))
