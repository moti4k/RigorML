"""A portable report with no remote assets. Treat every input label as untrusted text."""
import json
from pathlib import Path


def compose(template, report):
    payload = json.dumps(report, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    css = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
    template = template.read_text(encoding="utf-8").replace("__STYLE__", css)
    return template.replace("__REPORT__", payload.replace("<", "\\u003c"))


def render(report):
    return compose(Path(__file__).with_name("view.html"), report)
