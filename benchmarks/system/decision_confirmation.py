"""C96. Apply the C95 anonymous presentation protocol to a different source panel."""
import argparse
from pathlib import Path

from ml_system import decision, stability, workflow
from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.stability import freeze

from . import decision_ballot, decision_validation


def run(root, workers):
    spec = decision_validation.SPEC
    panel = read(root / "panel.json")
    if (read(root / "design.json")["protocol"] != sha(spec)
            or read(spec)["model"] != read(decision_ballot.SPEC)["model"]
            or set(panel) != {case["name"] for case in read(spec)["cases"]}):
        raise ValueError("Changed benchmark")
    freeze(root / "selection-lock.json", dict(
        panel=sha(root / "panel.json"), decisions=sha(Path(decision.__file__)),
        protocol=sha(spec), ballot=sha(Path(decision_ballot.__file__)), implementation=stability.sources(),
        runner=sha(Path(__file__))))
    (root / "menus").mkdir(exist_ok=True)
    hide = [root / "raw", *root.glob("*.csv"), *[root / "runs" / k / "run/private" for k in panel]]
    workflow.isolation_mode("macos")
    prefix = workflow.sandbox_command(hide)
    probe = [p / "targets.parquet" if p.name == "private" else p for p in hide if p.name != "raw"]
    workflow.command(["-c", workflow.ISOLATION_PROBE, *probe], prefix=prefix)
    workflow.command(["-m", "benchmarks.system.decision_ballot", "_tables", root], prefix=prefix)
    decision_ballot.votes(root, workers)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    run(args.root.resolve(), args.workers)
