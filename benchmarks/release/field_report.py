"""Build the portable release report from committed aggregates. No remote assets."""
import argparse
import json
from pathlib import Path

from benchmarks.system import repair_report
from ml_system import papers

HERE = Path(__file__).parent
SOURCE = HERE.parent/"system"


def load(path):
    return json.loads(path.read_text())


def payload():
    checked = repair_report.report()
    sensitivity = load(SOURCE/"repair"/"overlap.json")["tasks"]
    tasks = []
    for wave, folder in enumerate([SOURCE/"repair", SOURCE/"repair"/"transfer"],1):
        inputs = load(folder/"first.json")["tasks"]
        grades = load(folder/"grades.json")["tasks"]
        for key,row in grades.items():
            src = inputs[key]["input"]
            tasks.append(dict(id=key, name=src.get("dataset",key), wave=wave, sensitivity=sensitivity[key], **row))
    return dict(tasks=tasks, papers=list(papers.load().values()),
                books={p:load(SOURCE/"crossing"/(p+".json"))["pooled"] for p in ["early","later"]},
                horizon=load(SOURCE/"crossing"/"horizon.json"), summary=checked)


def build(out):
    data = json.dumps(payload(), ensure_ascii=False, allow_nan=False, separators=(",",":"))
    template = (HERE/"field_report.html").read_text()
    if template.count("__REPORT__") != 1:
        raise ValueError("Invalid report template")
    out.write_text(template.replace("__REPORT__", data.replace("<",r"\u003c")), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    build(parser.parse_args().out)
