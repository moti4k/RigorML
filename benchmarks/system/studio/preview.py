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
    return saved


def studies():
    from .budget import report
    from ..auto.review import chart

    participation = json.loads((HERE / "participation.json").read_bytes())
    if digest(participation["choice"]) != participation["seal"]:
        raise ValueError("Participation development receipt mismatch")
    from ..auto.portfolio_review import comparison

    return dict(
        selectors=comparison(),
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
    html = (ui / "index.html").read_text()
    style = (ui / "ui.css").read_text()
    scripts = ["charts.js", "inspector.js", "research.js", "ui.js"]
    js = "\n".join((ui / file).read_text() for file in scripts)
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


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--index", action="store_true", help="Include the extended evidence catalogue")
    args = cli.parse_args()
    args.out.write_text(render(args.index), encoding="utf-8")
