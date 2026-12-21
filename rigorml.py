"""RigorML · ML and AI engineering harness for Codex and Claude Code."""
import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import runpy
import os
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT / "benchmarks/campaign"
COMMANDS = {
    "session": ("ml_system.studio.session", "Connect this project to its live read-only Studio"),
    "auto": ("ml_system.auto", "Plan, freeze and audit a local research project"),
    "studio": ("ml_system.studio", "Inspect training, queue local jobs and monitor resource use"),
    "methods": ("ml_system.methods", "Inspect source-linked mechanisms and plan controlled transfer tests"),
    "eda": ("ml_system.eda", "Discover dependencies, localize out-of-fold errors and audit a frozen feature test"),
    "ideas": ("ml_system.ideas", "Read evidence, rank original ideas and learn from paired development trials"),
    "research": ("ml_system.fieldwork", "Plan a source review, identify data gaps and audit evidence"),
    "progress": ("ml_system.progress", "Check repeated trials before spending more compute"),
    "endurance": ("ml_system.endurance", "Extend a numeric binary classification search from 1 to 16 trials"),
    "waveform": ("ml_system.specialist", "Preserve a waveform control while searching on complete series"),
    "advisor": ("ml_system.advisor", "Prioritize classification trials from prior development records"),
    "lineage": ("ml_system.lineage", "Trace a recursive policy change from proposals to audit predictions"),
    "papers": ("ml_system.papers", "Read paired research claims and register a transfer test"),
    "repair": ("ml_system.repair", "Compare classification repairs against a preserved linear attempt"),
    "crossing": ("ml_system.crossing", "Stress-test six short-horizon rules on recorded quotes"),
    "reflect": ("ml_system.reflect", "Seal an answer before opening references, then measure each gap"),
    "readall": ("ml_system.readall", "Give a reader the entire eligible method catalogue"),
    "lab": ("ml_system.lab", "Compare research branches or run lab arena for paired model selection"),
    "execution": ("ml_system.execution_study", "Stress historical passive execution proxies across queue and latency assumptions"),
    "evolve": ("ml_system.evolution", "Test versioned research policies on disjoint source families"),
    "demo": ("benchmarks.system.workflow_demo", "Train and verify an offline example"),
    "run": ("ml_system.workflow", "Evaluate a CSV, retrieval or image contract"),
    "challenge": ("ml_system.challenge", "Keep a fitted original and test improvements on separate data"),
    "solve": ("ml_system.solve", "Test CSV prediction rules, numeric features and ensembles"),
    "diagnose": ("ml_system.diagnose", "Estimate paired uncertainty for a completed solve run"),
    "fit": ("ml_system", "Fit a trusted local predictor from a CSV"),
    "predict": ("ml_system", "Predict with a trusted local joblib model"),
    "classify": ("ml_system.classify", "Fit or serve calibrated probabilities for numeric or text CSVs"),
    "guard": ("ml_system.probability_guard", "Limit per-row log loss relative to baseline probabilities"),
    "threshold": ("ml_system.threshold", "Fit or apply a fold-median cutoff for binary F1"),
    "compare": ("ml_system.paired", "Compare two CSVs with paired row or group intervals"),
    "forecast": ("ml_system.forecast", "Forecast a daily series or backtest a horizon"),
    "submission": ("ml_system.submission", "Refit and replay a local competition CSV"),
    "solutions": ("ml_system.campaign.solutions", "Explore ranked approaches and compare teams offline"),
    "index": ("ml_system.campaign.scoped_index", "Search methods and ranked pipelines"),
    "evidence": ("ml_system.campaign.trial_lookup", "Find transfer tests, outcomes and papers"),
    "effects": ("ml_system.campaign.effects", "Compare reported gains and failures in ranked team writeups"),
    "atlas": ("ml_system.campaign.atlas", "Explore code paths and team reports in an offline HTML file"),
    "notebooks": ("ml_system.campaign.notebooks", "Search notebook steps, diagrams and matched differences"),
    "measured": ("ml_system.campaign.measured", "Inspect controlled local gains and losses by task"),
    "study": ("ml_system.campaign.study", "Connect diagnostics, public code, papers, controls and counterexamples"),
    "behavior": ("ml_system.behavior", "Compare observable actions on later sessions with a matched placebo"),
    "microstudy": ("ml_system.microstudy", "Measure delayed midpoint and two-sided quote diagnostics offline"),
    "investigate": ("ml_system.investigate", "Research a task, inspect development data and propose tests"),
    "probe": ("ml_system.probe", "Test a frozen investigation plan with paired development folds"),
    "pilot": ("ml_system.race", "Screen four classifiers under a ten-fit budget"),
    "audit": ("ml_system.selection_audit", "Replay development selection for a CSV run"),
    "trading": ("ml_system.trading", "Research market hypotheses and audit offline forecasts and costs"),
    "benchmarks": ("benchmarks.release.compare", "Rebuild comparisons from saved results"),
}


def link_skills(base, remove=False):
    """Refuse collisions before creating any links. Unlink only this checkout."""
    target = base.expanduser().resolve(strict=True) / ".agents" / "skills"
    links = []
    for path in sorted((ROOT / "skills").glob("*/SKILL.md")):
        src = path.parent
        dest = target / src.name
        if dest.is_symlink() and dest.resolve() == src:
            if remove:
                links.append((src, dest))
        elif not remove:
            if dest.is_symlink() or dest.exists():
                raise ValueError(f"Existing skill at {dest}. Choose another project or resolve the conflict.")
            links.append((src, dest))
    if not remove:
        target.mkdir(parents=True, exist_ok=True)
    for src, dest in links:
        if remove:
            dest.unlink()
        else:
            dest.symlink_to(src, target_is_directory=True)
    # The v1.6 installer created absolute links. Retire only our own renamed
    # router, after every collision check and the successful new install.
    legacy = target / "using-superml"
    retired = legacy.is_symlink() and legacy.readlink() == ROOT / "skills" / "using-superml"
    if retired:
        legacy.unlink()
    if remove:
        print(f"Removed {len(links) + int(retired)} links in {target}")
    else:
        print(f"Added {len(links)} links in {target}")


def doctor():
    """Check the checkout and packages without loading estimators or accessing the network."""
    coverage = json.loads((RESEARCH / "research-index-coverage-20261210.json").read_bytes())["portable"]
    bundle = coverage["bundle"]
    skills = {f.parent.name for f in (ROOT / "skills").glob("*/SKILL.md")}
    expected = {"ml-competition", "ml-debug", "ml-experiment", "ml-iterate", "ml-plan",
                "ml-research", "ml-trading", "ml-verify", "using-rigorml"}
    checks = [
        ("Python 3.12", sys.version_info[:2] == (3, 12), sys.version.split()[0]),
        ("Skill files", skills == expected, len(skills) if skills == expected else sorted(expected ^ skills)),
        ("Research index", sha256((RESEARCH / bundle["file"]).read_bytes()).hexdigest() == bundle["sha256"],
         f"{coverage['method_guides']} method guides"),
    ]
    # These two inputs are used by the evidence lookup and offline Studio.
    # Test the original bytes just as their graders do, even on Windows.
    from benchmarks.system.auto.portfolio_review import RESULT
    try:
        protocol = json.loads((RESEARCH / "reports/pizza-c73/results.json").read_bytes())["design"]["protocol"]
        anchors = {
            RESEARCH / "tasks/mle-pizza-c73.json": protocol,
            ROOT / "benchmarks/system/auto/transfer.json": RESULT,
        }
        changed = [p.name for p, digest in anchors.items()
                   if not p.is_file() or sha256(p.read_bytes()).hexdigest() != digest]
    except (OSError, KeyError, ValueError, TypeError):
        changed = ["evidence records"]
    checks.append(("Evidence file sample", not changed, ", ".join(changed) or "2 matching SHA256 digests"))
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE VIRTUAL TABLE probe USING fts5(body)")
        checks.append(("SQLite FTS5", True, sqlite3.sqlite_version))
    except sqlite3.OperationalError as e:
        checks.append(("SQLite FTS5", False, str(e)))
    finally:
        db.close()
    for line in (ROOT / "ml_system/requirements.txt").read_text().splitlines():
        package, wanted = line.split("==")
        try:
            actual = version(package)
        except PackageNotFoundError:
            actual = "missing"
        checks.append((f"{package} {wanted}", actual == wanted, actual))
    for label, good, detail in checks:
        print(f"{'OK' if good else 'CHECK':5} {label:<26} {detail}")
    if not all(good for _, good, _ in checks):
        if changed:
            print("Keep local changes. Retry in a fresh checkout with LF line endings or a fresh source archive.")
        if any(not good and label != "Evidence file sample" for label, good, _ in checks):
            print("Use Python 3.12 and run python -m pip install -r ml_system/requirements.txt.")
        return 1
    print("Core dependencies ready. The demo checks the selected isolation backend.")
    return 0


def brief(args):
    """Give the agent a short experiment plan with prerequisites and source links."""
    from ml_system.campaign import briefing
    if not args.text.strip() or args.limit < 1:
        raise ValueError("Provide a nonempty brief and a positive limit")
    if getattr(args, "reranker", None) and not args.encoder:
        raise ValueError("A local reranker requires --encoder")
    if getattr(args, "encoder", None) and not args.semantic:
        raise ValueError("Use --encoder together with --semantic")
    if getattr(args, "with_code", False) and not args.semantic:
        raise ValueError("Use --with-code together with --semantic")
    if getattr(args, "semantic", False):
        from ml_system.semantic import retrieve
        if args.source != "all" or args.with_trials:
            raise ValueError("Semantic retrieval already includes all source types and local trials")
        if set(args.available) & set(args.unavailable):
            raise ValueError("Contradictory capabilities")
        profile = {"available": args.available, "unavailable": args.unavailable}
        if args.encoder:
            from ml_system.semantic_dense import batch
            result = batch([args.text], encoder=args.encoder, reranker=args.reranker, device=args.device,
                           profile=profile, limit=args.limit, exclude=args.exclude)[0]
            items = result["reranked" if args.reranker else "fused"]
        else:
            items = retrieve(args.text, profile=profile, limit=args.limit, exclude=args.exclude)
        extra = {}
        if args.with_code:
            from ml_system.code_analogies import connect
            extra["code"] = connect(args.text, items, exclude=args.exclude, limit=args.limit)
            if args.exclude:
                extra["code_policy"] = "Excluded source lineages disable notebook examples"
        if args.json:
            print(json.dumps({"matches": items, **extra}, indent=2, ensure_ascii=False))
        elif not items:
            print("No supported analogy. Keep the data-only hypothesis.")
        else:
            for item in items:
                print(f"## {item['title']} ({item['id']})")
                print(item["mechanism"], item["experiment"], item["scope"], item["source"], sep="\n")
                if item["missing"]:
                    print("Check prerequisites · " + ", ".join(item["missing"]))
            for snippet in extra.get("code", []):
                print(" → ".join(snippet["edge"]), snippet["source"], snippet["interpretation"], sep="\n")
            if "code_policy" in extra:
                print(extra["code_policy"])
        return
    cards, checksum = briefing.catalog()
    result = briefing.search(cards, args.text, args.available, args.unavailable,
                             source=args.source, limit=args.limit, exclude=args.exclude)
    supplement = {}
    if args.with_trials:
        try:
            from ml_system.campaign.trial_lookup import context
        except ModuleNotFoundError as e:
            raise ValueError("Install the core requirements for --with-trials") from e
        local = context(args.text, args.available, args.unavailable, args.exclude, args.limit)
        supplement = dict(trials=local["trials"], policy=local["policy"])
    if not args.exclude and args.source == "all":
        from ml_system.trading import market_tracks
        tracks = market_tracks(args.text)
    else:
        tracks = []
    paths = []
    if not args.exclude and args.source in ("competition", "all") and not args.unavailable:
        from ml_system.campaign.solutions import related
        paths = related(args.text, min(2, args.limit))
    if args.json:
        routing = {"market_tracks": tracks} if tracks else {}
        if paths:
            routing["solution_paths"] = paths
        print(json.dumps({**routing, "catalog_sha256": checksum, **result, **supplement}, indent=2, ensure_ascii=False))
        return
    print(f"# {args.text.strip()}")
    if tracks:
        print('Market checks available with python -m rigorml trading plan "your task" ' +
              " ".join("--track " + t for t in tracks))
    if not paths and not any(result.values()) and not supplement.get("trials"):
        print("\nNo matching cards. Try a broader mechanism or a different source.")
    for key, title in (("ready", "Ready to test"), ("needs_data", "Check availability"),
                       ("incompatible", "Blocked by the brief")):
        if not result[key]:
            continue
        print(f"\n## {title}")
        for card in result[key]:
            print(f"\n- {card['title']} ({card['id']})")
            if card["blocking_capabilities"]:
                print("  Blocked by " + ", ".join(card["blocking_capabilities"]))
            if card["unverified_capabilities"]:
                print("  Verify " + ", ".join(card["unverified_capabilities"]))
            print("  " + card["experiment"])
            print("  " + card["scope"])
            for item in card["evidence"][:2]:
                if "competition" in item:
                    print(f"  [{item['competition']} · #{item['rank']}]({item['node']['evidence']})")
                else:
                    print(f"  [{item['title']}]({item['url']})")

    if paths:
        print("\n## Related approaches · check prerequisites before testing")
        for path in paths:
            print(f"- [{path['title']} · #{path['rank']}]({path['url']})")
            print("  " + " → ".join(path["path"]))
            print("  Proposed comparison · " + path["test"])
    if supplement:
        print("\n## Local experiments")
        if not supplement["trials"]:
            print("No matching experiments after source filtering.")
        for trial in supplement["trials"]:
            print(f"\n- {trial['id']} · {trial['decision']} · {trial['mechanism']}")
            print("  " + trial["scope"])
            if trial["blocked_by"]:
                print("  Blocked by " + ", ".join(trial["blocked_by"]))
            if trial["missing"]:
                print("  Verify " + ", ".join(trial["missing"]))
            print("  " + trial["evidence"][0]["path"])


def main():
    parser = argparse.ArgumentParser(prog="python -m rigorml", description=__doc__,
                                     epilog="Use COMMAND --help for the native arguments of each runner.")
    cli = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    cli.add_parser("doctor", help="Check the core environment and bundled index")
    install = cli.add_parser("codex", help="Link skills into a project or your home directory")
    location = install.add_mutually_exclusive_group(required=True)
    location.add_argument("--project", type=Path, help="Existing project directory")
    location.add_argument("--user", action="store_true", help="Apply to all your projects")
    install.add_argument("--remove", action="store_true", help="Remove this checkout's links")
    plan = cli.add_parser("brief", help="Find testable ideas and missing data from a task description")
    plan.add_argument("text")
    plan.add_argument("--available", action="append", default=[])
    plan.add_argument("--unavailable", action="append", default=[])
    plan.add_argument("--source", choices=("all", "paper", "competition"), default="all")
    plan.add_argument("--limit", type=int, default=2, help="Results per category")
    plan.add_argument("--exclude", action="append", default=[], help="Exclude a source slug from ideas and trials")
    plan.add_argument("--encoder", type=Path, help="Local BGE-M3 directory")
    plan.add_argument("--reranker", type=Path, help="Local BGE reranker v2 M3 directory")
    plan.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    plan.add_argument("--with-code", action="store_true", help="Trace compatible notebook call sites")
    plan.add_argument("--semantic", action="store_true", help="Hybrid multilingual retrieval with lineage filtering")
    plan.add_argument("--with-trials", action="store_true", help="Include local experiments and failed transfers")
    plan.add_argument("--json", action="store_true", help="Return all evidence fields")
    for command, (_, description) in COMMANDS.items():
        cli.add_parser(command, help=description, add_help=False)
    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
        command = sys.argv[1]
        if command not in ("fit", "predict"):
            sys.argv.pop(1)
        try:
            if command == "session":
                from ml_system.studio.session import main as session
                return session()
            runpy.run_module(COMMANDS[command][0], run_name="__main__", alter_sys=True)
        except ModuleNotFoundError as e:
            parser.error(f"{e}. Run python -m rigorml doctor and check optional dependencies.")
        return
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            return doctor()
        if args.command == "codex":
            return link_skills(Path.home() if args.user else args.project, args.remove)
        return brief(args)
    except (OSError, ValueError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    mode = os.environ.get("RIGORML_STUDIO", "auto" if os.environ.get("CODEX_THREAD_ID") else "off")
    if mode == "auto":
        from ml_system.studio.session import observe

        with observe(sys.argv[1:], COMMANDS):
            sys.exit(main())
    sys.exit(main())
