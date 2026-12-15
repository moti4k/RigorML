"""Route a free-form task without imposing a fixed model, trainer or metric."""

import json
from .. import fieldwork


def start(goal, data, domain, mode):
    job = fieldwork.plan(goal, data, domain, mode)
    plan = dict(
        independent="Keep the solver's own code or existing production model. Record assumptions and a prediction before retrieving solutions when blindness matters.",
        evidence="Research the data source, best known baselines, failure reports and analogous mechanisms. Record what you actually checked.",
        experiment="Compare at equal cost on matched units. Predeclare an outcome that would change the design.",
        decision="Report the user metric, per-unit failures, total cost, uncertainty and deployment constraints.",
    )
    if mode == "blind":
        plan["evidence"] = (
            "Use only allowed task materials. Keep research on prior solutions outside the blind run."
        )
    job["research"] = plan
    job["routes"] = [
        dict(
            path="native",
            when="Existing project, unsupported grader, unusual output, or a stronger custom approach",
            action="Use the original evaluator, data interfaces and prediction contract. Preserve executable code, a control, timing and immutable decisions.",
        ),
        dict(
            path="auto open",
            when="Scalar outcome, multiclass probability or grouped ranking available in aligned rows",
            action="Export a training view. Supply arbitrary predictors or compete with the numerical mechanism search. Freeze before audit.",
        ),
        dict(
            path="auto run",
            when="A supported local card is a useful starting point for the declared metric",
            action="Set the actual resource budget and verify held predictions. Keep the starter as a control.",
        ),
    ]
    if domain == "market":
        job["routes"] = [
            job["routes"][0],
            dict(
                path="auto run",
                when="Matched historical depth snapshots",
                action="Compare to no action. Stress observed prices, fees and delays. Keep execution and prediction evidence separate.",
            ),
        ]
    job["questions"] = []
    if data != "ready":
        job["questions"] = [
            "Which representative inputs and labels can be made available, and at what decision time?",
            "Which access rights, retention and acquisition costs apply?",
        ]
        job["next"] = (
            "Use allowed catalogues and local files first. Ask only for gaps that affect feasibility."
        )
    else:
        job["next"] = (
            "Read the existing evaluator, split rules and resource envelope before choosing a route."
        )
    return job


def bind(cmds):
    t = cmds.add_parser(
        "brief", help="Start with any ML goal, including tasks outside the bundled evaluators"
    )
    t.add_argument("goal")
    t.add_argument("--data", choices=tuple(fieldwork.DATA), default="ready")
    t.add_argument("--domain", choices=tuple(fieldwork.DOMAINS), default="general")
    t.add_argument("--mode", choices=("open", "blind", "offline"), default="offline")


def main(a):
    print(json.dumps(start(a.goal, a.data, a.domain, a.mode), ensure_ascii=False, indent=2))
