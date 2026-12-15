"""Build the offline Studio tour from the public, sanitized recording only."""

import argparse
import json
from pathlib import Path
from .review import HERE, summary
from ml_system.methods import cards


def render():
    ui = HERE.parents[2] / "ml_system/studio"
    state = json.loads((HERE / "recording.json").read_bytes())
    if not state["recorded"] or state["control"] or any(j["status"] != "done" for j in state["jobs"]):
        raise ValueError("Expected the public recording")
    results = dict(
        panel=summary(json.loads((HERE / "rounds.json").read_bytes())),
        weeks=json.loads((HERE / "results.json").read_bytes()),
    )
    data = json.dumps(dict(state=state, results=results, methods=cards()), allow_nan=False).replace(
        "<", r"\u003c"
    )
    html = (ui / "index.html").read_text()
    style = (ui / "ui.css").read_text()
    js = (ui / "ui.js").read_text()
    policy = """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'">"""
    return (
        html.replace("<title>", policy + "<title>")
        .replace('<link rel="stylesheet" href="/ui.css">', f"<style>{style}</style>")
        .replace('<script defer src="/ui.js"></script>', "")
        .replace(
            "</body>",
            f'<script type="application/json" id="recording">{data}</script><script>{js}</script></body>',
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.write_text(render(), encoding="utf-8")
