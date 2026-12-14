"""Build a self-contained offline reader from recorded decisions and grades."""
from pathlib import Path
import argparse
import json

ROOT = Path(__file__).resolve().parents[2]


def data():
    from benchmarks.system.idea_recall import stats
    from ml_system.idea_memory import summarize, verdict
    base = ROOT / "benchmarks/system"

    def read(rel):
        return json.loads((base / (rel+".json")).read_text())

    def example(name):
        return json.loads((ROOT / "examples/ideas" / (name+".json")).read_text())

    recall = read("priority/recall")
    if stats(recall["queries"]) != recall["summary"]:
        raise ValueError("Broken recall table")
    panels = {}
    for folder, name in [("challenge", "comparison"), ("priority", "results")]:
        result = read(f"{folder}/{name}")
        choices = read(folder+"/sealed")["choices"]
        grades = read(folder+"/grade")
        if folder == "priority":
            choices = {k: v["picks"] for k, v in choices.items()}
        else:
            for k, decisions in read("challenge/inner").items():
                for arm, row in decisions.items():
                    choices[k]["solo+"+arm] = choices[k][arm if row["replace"] else "solo"]
        for task, row in result["tasks"].items():
            for arm, value in row.items():
                model = choices[task][arm]
                actual = (grades[task][model]["balanced_accuracy"] if folder == "challenge"
                          else grades[task]["models"][model]["score"])
                if value != actual:
                    raise ValueError("Grade differs from decision")
        panels[folder] = dict(result, recipes=choices)
    rows = example("lessons")
    changes = summarize(example("context"), rows)
    panel = [dict(key=r["method"].partition(":")[-1], action=verdict(r), effect=100*(r["candidate"]-r["control"]),
                  width=100*r["half_width"], change=changes[r["method"]]["adjustment"]) for r in rows]
    reg = read("reader116/results")
    picks = read("reader116/expanded")["picks"]
    grades = read("reader116/grade")
    for task, row in reg["ratios"].items():
        for arm, value in row.items():
            raw = grades[task]
            if value != raw[picks[task][arm]]["rmse"]/raw["mean"]:
                raise ValueError("Invalid regression ratio")
    return dict(panels=panels, recall=recall["summary"], lessons=panel, regression=reg, choices=picks)


def build(out):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(data(), sort_keys=True, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    if template.count("__REPORT__") != 1:
        raise ValueError("Missing or repeated data marker")
    out.write_text(template.replace("__REPORT__", payload), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
