"""Post-hoc provider removal on frozen votes. Score only previously fitted ordered panels."""

from collections import Counter
import json
from pathlib import Path

from benchmarks.system.auto.web_study.propose import PATTERNS


def panel(row, excluded=None):
    counts = Counter()
    for signal in row["signals"]:
        if signal["provider"] != excluded:
            counts.update(signal["methods"])
    return ["logistic", *sorted(PATTERNS, key=lambda k: -counts[k])[:2]]


def review(decisions, scores):
    rows = decisions["web"]
    output = {}
    for provider in ("pmlr", "crossref", "europepmc", "github", "stats"):
        changes = {}
        means = []
        for task, r in rows.items():
            if panel(r) != r["panel"]:
                raise ValueError("Decision changed")
            alternative = panel(r, provider)
            known = [
                arm["tasks"][task]["mean"]
                for arm in scores.values()
                if arm["tasks"][task]["panel"] == alternative
            ]
            if alternative != r["panel"]:
                changes[task] = dict(
                    before=r["panel"], after=alternative, observed=bool(known)
                )
            if known:
                if max(known) - min(known) > 1e-10:
                    raise ValueError("Same candidate order, conflicting grading")
                means.append(known[0])
        output[provider] = dict(
            changed=changes,
            covered=len(means),
            mean=sum(means) / len(rows) if len(means) == len(rows) else None,
        )
    return output


if __name__ == "__main__":
    root = Path(__file__).parent
    print(
        json.dumps(
            review(
                json.loads((root / "decisions.json").read_bytes()),
                json.loads((root / "scores.json").read_bytes())["results"],
            ),
            indent=2,
        )
    )
