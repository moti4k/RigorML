"""Plan, run and replay a private research project. Team execution requires explicit opt-in."""

import argparse
import json
from pathlib import Path
import sys

from ..arena.budget import flags
from . import refit_choice, shortlist, block_search, execution_audit, export_check, scout, stages, team, watch
from . import allocate, autopilot, brief, challenger, continuation, fidelity, horizon, horizon_review, identity, lag_audit, launch, meter, omissions, sources, time_report, tracker


def main():
    cli = argparse.ArgumentParser(prog="python -m rigorml auto", description=__doc__)
    cmds = cli.add_subparsers(dest="action", required=True)
    light = {
        "scout": scout,
        "shortlist": shortlist,
        "refit-choice": refit_choice,
        "team": team,
        "check-probabilities": export_check,
        "watch": watch,
        "checkpoints": stages,
        "unattended": autopilot,
        "track": tracker,
        "time-report": time_report,
        "allocate": allocate,
        "fidelity": fidelity,
        "horizon": horizon,
        "challenger": challenger,
        "delay-audit": lag_audit,
        "execution-audit": execution_audit,
        "block-search": block_search,
        "horizon-review": horizon_review,
        "launch": launch,
        "brief": brief,
        "continue": continuation,
        "identity": identity,
        "meter": meter,
        "sources": sources,
        "review-code": omissions,
    }
    if len(sys.argv) > 1 and sys.argv[1] == "graph":
        from . import knowledge

        light["graph"] = knowledge
    if len(sys.argv) > 1 and sys.argv[1] == "passive-queue":
        from . import queue_report

        light["passive-queue"] = queue_report
    if len(sys.argv) > 1 and sys.argv[1] == "forecast-value":
        from . import forecast_value

        light["forecast-value"] = forecast_value
    if len(sys.argv) > 1 and sys.argv[1] == "visibility":
        from . import visibility

        light["visibility"] = visibility
    if len(sys.argv) > 1 and sys.argv[1] == "frontier":
        from . import frontier

        light["frontier"] = frontier
    # Loading the full research stack would pull unrelated text and model packages
    # into the event-count diagnostic. Leave the root help inventory intact.
    if len(sys.argv) > 1 and sys.argv[1] == "overflow":
        from . import overflow

        light["overflow"] = overflow
    if len(sys.argv) > 1 and sys.argv[1] == "intensity":
        from . import arrival

        light["intensity"] = arrival
    if len(sys.argv) > 1 and sys.argv[1] == "boost-study":
        from . import boost_study

        light["boost-study"] = boost_study
    if len(sys.argv) > 1 and sys.argv[1] == "timecheck":
        from . import timecheck

        light["timecheck"] = timecheck
    if len(sys.argv) > 1 and sys.argv[1] == "rank-risk":
        from . import rank_risk

        light["rank-risk"] = rank_risk
    if len(sys.argv) > 1 and sys.argv[1] == "support":
        from . import support

        light["support"] = support
    if len(sys.argv) > 1 and sys.argv[1] == "pair-scan":
        from . import pair_scan

        light["pair-scan"] = pair_scan
    if len(sys.argv) > 1 and sys.argv[1] == "regimes":
        from . import regimes

        light["regimes"] = regimes
    if len(sys.argv) > 1 and sys.argv[1] == "split-twins":
        from . import split_twins

        light["split-twins"] = split_twins
    # Tracker and planning commands also work in a bare Python checkout.
    if len(sys.argv) > 1 and sys.argv[1] in light:
        module = light[sys.argv[1]]
        module.bind(cmds)
        try:
            return module.main(cli.parse_args())
        except (OSError, ValueError, TypeError, KeyError, TimeoutError) as e:
            cli.error(str(e))
    from . import (
        angle_trial,
        arrival,
        bands,
        boost_study,
        catalog,
        contribution,
        directions,
        frontier,
        clock_review,
        friction,
        information,
        interaction_trial,
        knowledge,
        memory,
        mix,
        open_search,
        overflow,
        panel_forecast,
        pilot,
        project,
        pair_scan,
        rank_risk,
        regimes,
        split_twins,
        support,
        research,
        seasonal,
        synthesis,
        timecheck,
        queue_report,
        forecast_value,
        visibility,
    )

    actions = dict(
        **light,
        intensity=arrival,
        overflow=overflow,
        timecheck=timecheck,
        bands=bands,
        catalog=catalog,
        contribution=contribution,
        directions=directions,
        frontier=frontier,
        friction=friction,
        clocks=clock_review,
        visibility=visibility,
        graph=knowledge,
        memory=memory,
        mix=mix,
        pilot=pilot,
        seasonal=seasonal,
        synthesize=synthesis,
        interact=interaction_trial,
        open=open_search,
        research=research,
        math=information,
    )
    actions["passive-queue"] = queue_report
    actions["forecast-value"] = forecast_value
    actions["boost-study"] = boost_study
    actions["panel-forecast"] = panel_forecast
    actions["panel-trial"] = angle_trial
    actions["pair-scan"] = pair_scan
    actions["regimes"] = regimes
    actions["split-twins"] = split_twins
    actions["rank-risk"] = rank_risk
    actions["support"] = support
    for module in actions.values():
        module.bind(cmds)
    cmds.add_parser("coverage", help="Verify the notebook archive and count evidence by type")
    spec = cmds.add_parser("plan", help="Review a task and identify data requirements")
    spec.add_argument("card", type=Path)
    spec.add_argument("--data", choices=("ready", "thin", "missing"), default="ready")
    merge = cmds.add_parser("join", help="Align signed trade volume with book clocks offline")
    for key in ("book", "tape", "output"):
        merge.add_argument(key, type=Path)
    merge.add_argument("--lag-ms", type=int, required=True)
    merge.add_argument("--start-ms", type=int)
    merge.add_argument("--stop-ms", type=int)
    merge.add_argument("--manifest-sha256", help="Read tape as a pinned list with coverage per session")
    run = cmds.add_parser("run", help="Use a new private directory and print the frozen receipt")
    verify = cmds.add_parser("verify", help="Refit and audit a frozen run, or verify its report")
    for p in (run, verify):
        p.add_argument("root", type=Path)
        p.add_argument("data", type=Path)
        p.add_argument("card", type=Path)
    flags(spec)
    flags(run)
    run.add_argument("--policy", choices=project.POLICIES, default="adaptive")
    run.add_argument("--stop-after-freeze", action="store_true")
    run.add_argument(
        "--skip-review", action="store_true", help="Skip post-selection catalog retrieval"
    )
    verify.add_argument("--expect", required=True)
    a = cli.parse_args()
    try:
        if a.action in actions:
            return actions[a.action].main(a)
        if a.action == "coverage":
            from .coverage import inventory

            print(json.dumps(inventory(), indent=2, sort_keys=True))
            return
        if a.action == "join":
            from .join import join

            digest = join(
                a.book, a.tape, a.output, lag_ms=a.lag_ms, start_ms=a.start_ms, stop_ms=a.stop_ms,
                manifest_sha256=a.manifest_sha256,
            )
            print(json.dumps(dict(receipt=digest)))
            return
        card = json.loads(a.card.read_bytes())
        if a.action == "plan":
            print(json.dumps(project.plan(card, a.data, effort=a.effort, fit_workers=a.fit_workers), indent=2, ensure_ascii=False))
            return
        if a.action == "run":
            ticket = project.freeze(a.root, a.data, card, policy=a.policy, review=not a.skip_review,
                                    effort=a.effort, fit_workers=a.fit_workers)
            print(json.dumps(dict(stage="frozen", receipt=ticket)), flush=True)
            if a.stop_after_freeze:
                return
        else:
            ticket = a.expect
        result = project.verify(a.root, a.data, card, ticket)
        print(
            json.dumps(
                {k: result[k] for k in ("receipt", "selected", "check", "metric", "score")},
                allow_nan=False,
            )
        )
    except (OSError, ValueError, TypeError, KeyError, TimeoutError) as e:
        cli.error(str(e))


if __name__ == "__main__":
    main()
