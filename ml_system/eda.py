"""Development-only dependency screens, out-of-fold error analysis and matched tests."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from .deep_eda.design import Contract, Design, METRICS
from .deep_eda.engine import analyze
from .idea_memory import fingerprint

FILES = {"report.json", "report.html", "proposals.json"}


def demonstration():
    """Synthetic demand with an interaction and a deliberately noisier product group."""
    rng = np.random.default_rng(815)
    n = 2400
    traffic, offer, temperature, noise = rng.normal(size=(4, n))
    region = rng.choice(["north", "south", "west"], n, p=[.48, .32, .20])
    demand = 80+5*traffic+3*temperature+8*traffic*offer+(2+6*(region == "west"))*noise
    return pd.DataFrame(dict(traffic=traffic, discount=offer, temperature=temperature, region=region,
                             stock=rng.normal(size=n), constant=1, demand=demand)), Contract("demand", "regression", "iid")


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n"


def load_csv(path):
    if not path.is_file() or path.stat().st_size > 256*1024**2:
        raise ValueError("Provide a local uncompressed UTF-8 CSV up to 256 MiB")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
        if not header or any(not s.strip() for s in header) or len(set(header)) != len(header):
            raise ValueError("Use unique, nonempty column names")
    frame = pd.read_csv(path, encoding="utf-8-sig", compression=None, low_memory=False)
    if list(frame) != header or not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("Check CSV column count and quoting")
    return frame


def inventory(folder, names):
    return {f: sha256((folder/f).read_bytes()).hexdigest() for f in sorted(names)}


def verify(folder, expected=None):
    """The optional manifest digest should come from the original command, stored separately."""
    receipt = json.loads((folder/"manifest.json").read_text())
    if not isinstance(receipt, dict) or set(receipt) != {"schema", "files"} or receipt["schema"] != "superml.eda/1":
        raise ValueError("Unknown format")
    names = receipt["files"]
    if not isinstance(names, dict) or set(names) not in (FILES, FILES | {"members.csv"}):
        raise ValueError("Wrong set of outputs")
    if any((folder/f).is_symlink() for f in names) or inventory(folder, names) != names:
        raise ValueError("Changed outputs")
    head = fingerprint(receipt)
    if expected is not None and head != expected:
        raise ValueError("Different receipt")
    report = json.loads((folder/"report.json").read_text())
    if report["proposals"] != json.loads((folder/"proposals.json").read_text()):
        raise ValueError("Proposals changed")
    return head, report


def publish(out, report, members=None):
    from .deep_eda.view import render
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.is_symlink():
        raise ValueError("Use a new report directory to preserve earlier runs")
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp)/"bundle"
        staging.mkdir(mode=0o700)
        files = FILES.copy()
        (staging/"report.json").write_text(encode(report), encoding="utf-8")
        (staging/"report.html").write_text(render(report), encoding="utf-8")
        (staging/"proposals.json").write_text(encode(report["proposals"]), encoding="utf-8")
        if members is not None:
            members.to_csv(staging/"members.csv", index=False)
            files.add("members.csv")
        manifest = dict(schema=report["schema"], files=inventory(staging, files))
        (staging/"manifest.json").write_text(encode(manifest), encoding="utf-8")
        head, _ = verify(staging)
        staging.rename(out)
    return head


def summary(head, report):
    from .studio.session import publish as show
    audit = report["audit"]
    show(metric=report["metric"], baseline=audit.get("control"), value=audit.get("policy"),
         direction="max" if report["metric"]=="accuracy" else "min", proposals=len(report["proposals"]), quarantined=len(report["quarantine"]),
         rows=report["rows"], audit_rows=report["layout"]["audit"]["rows"],
         synthetic=bool(report.get("synthetic_demo")), receipt=head)
    return dict(schema=report["schema"], receipt=head, layout=report["layout"], metric=report["metric"],
                reference=report["reference"], policy=report["policy"], quarantined=len(report["quarantine"]),
                decision=report["decision"], audit=report["audit"],
                proposals=len(report["proposals"]), selection_sha256=report["selection_sha256"])


def main():
    parser = argparse.ArgumentParser(prog="python -m rigorml eda", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("scan", "layout", "demo", "verify"):
        p = commands.add_parser(name, help={"demo":"Run a reproducible synthetic case",
            "scan":"Analyze a local development CSV", "layout":"Print paired training masks to a new CSV",
            "verify":"Check an existing bundle against its saved hashes"}[name])
        if name in ("layout", "scan"):
            p.add_argument("data", type=Path)
            p.add_argument("--target", required=True)
            p.add_argument("--task", required=True, choices=METRICS)
            p.add_argument("--metric", choices=[m for t in METRICS.values() for m in t])
            p.add_argument("--split", required=True, choices=["iid", "group", "time"])
            p.add_argument("--time", help="Numeric or ISO timestamp column")
            p.add_argument("--series", help="Separate event streams in a time split")
            p.add_argument("--gap", type=int, default=0, help="Purge this many distinct timestamps at every cutoff")
            p.add_argument("--group", help="Entity held out as a unit in a group split")
            p.add_argument("--drop", action="append", default=[], help="Exclude identifiers or unavailable columns")
            p.add_argument("--categorical", action="append", default=[], help="Declare a numeric code as categorical")
            p.add_argument("--seed", type=int, default=150)
        if name == "scan":
            p.add_argument("--permutations", type=int, default=499)
            p.add_argument("--margin", type=float, default=.005, help="Minimum relative loss reduction")
            p.add_argument("--predictions", type=Path, help="External forecasts joined by layout token, diagnostics only")
        if name in ("scan", "demo"):
            p.add_argument("--policy", choices=("guarded", "explore"), default="guarded",
                           help="Require a positive lower bound (guarded) or use the margin alone (explore)")
            p.add_argument("--members", action="store_true", help="Include private row positions and slice memberships")
        if name == "verify":
            p.add_argument("--expect", help="Receipt digest from the original command")
        p.add_argument("out", type=Path, help="New CSV for layout or report directory for other commands")
    args = parser.parse_args()
    try:
        if args.action == "verify":
            print(encode(summary(*verify(args.out, args.expect))))
            return
        if args.out.exists() or args.out.is_symlink():
            raise ValueError("Choose an unused path to preserve earlier runs")
        if args.action == "demo":
            frame, spec = demonstration()
        else:
            frame = load_csv(args.data)
            spec = Contract(**{k: v for k, v in vars(args).items() if k in Contract.__dataclass_fields__})
        if args.action == "layout":
            layout = Design(frame, spec).layout()
            args.out.parent.mkdir(parents=True, exist_ok=True)
            layout.to_csv(args.out, index=False, mode="x")
            print(encode(dict(rows=len(layout), predictions=int((layout.phase != "unused").sum()))))
            return
        path = getattr(args, "predictions", None)
        outcome = analyze(frame, spec, load_csv(path) if path else None, include_members=args.members, policy=args.policy)
        report, members = outcome if args.members else (outcome, None)
        if args.action == "demo":
            report["synthetic_demo"] = True
        head = publish(args.out, report, members)
        print(encode(summary(head, report)))
    except (ValueError, KeyError, TypeError, OSError, csv.Error, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
