"""C97. Post-grade paired diagnostics. No changes to either frozen study."""
import argparse
from collections import Counter
import json
from pathlib import Path

from ml_system.diagnose import inspect
from ml_system.sealed import read
from ml_system.stability import freeze

ROOT = Path(__file__).parent
ARTIFACT = ROOT / "decision-c97.json"


def summarize(data, reports=ROOT):
    counts = {}
    for study in ("c95", "c96"):
        panels = read(reports / f"decision-{study}-results.json")["panels"]
        selected = data[study]
        if set(selected) != set(panels):
            raise ValueError("Missing or unexpected diagnostic panel")
        status = {}
        for key, row in selected.items():
            ref = panels[key]
            if (row["selected"] != ref["scores"]["selected"] or row["freeze"] != ref["freeze"]
                    or row["seed"] != 97 or row["draws"] != 2000 or row["units"] != ref["units"]
                    or not 0 <= row["valid"] <= row["draws"]):
                raise ValueError("Mismatched experiment")
            contrasts = row["comparisons"]
            expected = {"incumbent", "pooled", "mean_alternative_score"}
            if study == "c96":
                expected.add("transfer")
            if row["metric"] == "f1":
                expected.add("same_probabilities_at_0.5")
            if set(contrasts) != expected:
                raise ValueError("Unexpected contrast")
            for name, result in contrasts.items():
                target = result["reference"]
                if name == "mean_alternative_score":
                    target = (ref["scores"]["alternative0"] + ref["scores"]["alternative1"]) / 2
                elif name in ref["scores"]:
                    target = ref["scores"][name]
                if (target != result["reference"] or
                        (row["selected"]-target)*(1 if ref["higher"] else -1) != result["gain"]):
                    raise ValueError("Inconsistent comparator")
                lower, upper = result["interval"]
                state = ("insufficient_units" if row["valid"] < 2 else "positive" if lower > 1e-12
                         else "negative" if upper < -1e-12 else "unresolved")
                if state != result["status"]:
                    raise ValueError("Incorrect sign")
                status.setdefault(name, Counter())[state] += 1
        counts[study] = {k: dict(v) for k, v in status.items()}
    return counts


def collect(roots, reports):
    results = {}
    for name, root in zip(("c95", "c96"), roots, strict=True):
        panels = read(root / "results.json")["panels"]
        results[name] = {key: inspect(root / "runs" / key / "run") for key in panels}
    return dict(panels=results, counts=summarize(results, reports))


def verify(path, reports=ROOT):
    report = read(path)
    if report["counts"] != summarize(report["panels"], reports):
        raise ValueError("Changed diagnostic summary")
    return report["counts"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", nargs=2, type=Path, metavar=("C95", "C96"))
    cli.add_argument("--reports", type=Path, default=ROOT, help="Directory holding the two collected results files")
    cli.add_argument("--output", type=Path, default=ARTIFACT)
    args = cli.parse_args()
    if args.collect:
        if not args.output.parent.is_dir():
            cli.error("Choose an existing output directory")
        freeze(args.output, collect(args.collect, args.reports))
    print(json.dumps(verify(args.output, args.reports), indent=2))
