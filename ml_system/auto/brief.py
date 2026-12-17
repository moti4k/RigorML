"""Route a free-form task without imposing a fixed model, trainer or metric."""

import json
from pathlib import Path
from . import allocate, intake, routes, sources, tracker
from .. import fieldwork


def start(
    goal,
    data,
    domain,
    mode,
    *,
    purpose="general",
    metric=None,
    native=False,
    focused=False,
    budget_minutes=None,
):
    if budget_minutes is not None and (
        type(budget_minutes) is not int or budget_minutes <= 0
    ):
        raise ValueError("Specify a positive budget in minutes")
    job = fieldwork.plan(goal, data, domain, mode)
    if budget_minutes is not None:
        job["budget_minutes"] = budget_minutes
    route = routes.decide(domain, purpose, metric, native)
    job["decision"] = route
    if not focused:
        job["data_review"] = sources.plan(dict(domain=domain, goal=goal), mode=mode)
    plan = dict(
        independent="Keep the solver's own code or existing production model. Record assumptions and a prediction before retrieving solutions when blindness matters.",
        evidence="Research the data source, best known baselines, failure reports and analogous mechanisms. Record what you actually checked.",
        experiment="Compare at equal cost on matched units. Predeclare an outcome that would change the design. Separate feasibility checks from quality. State the minimum data coverage, context and training duration each mechanism needs. Test early rankings against complete curves before eliminating slow starters (FIDELITY.md).",
        decision="Report the user metric, per-unit failures, total cost, uncertainty and deployment constraints.",
    )
    if mode == "blind":
        plan["evidence"] = (
            "Use only allowed task materials. Keep research on prior solutions outside the blind run."
        )
    if mode == "offline":
        plan["evidence"] = (
            "Review permitted local materials only. Record gaps and competing explanations."
        )
    plan["discovery"] = {
        "market": "Replay receipt and decision clocks with actual outages, unfilled orders, fees and a no-action control.",
        "series": "Replay label release and revision clocks. Inspect errors across horizons and unseen series.",
        "retrieval": "Check eligible candidates, missing exposure, repeated users and the cost of excluding new items.",
        "text": "Audit near copies, source and author splits, annotation disagreement and changing vocabularies.",
        "vision": "Group near copies by scene or subject. Test whether metadata and backgrounds alone predict the label.",
        "general": "Contrast main effects and interactions. Test redundant columns and previously unseen entities.",
    }[domain]
    plan["discovery"] += " Derive a counterexample and a negative control. Confirm on new units. See DISCOVERY.md."
    if mode == "open":
        plan["evidence"] += (
            " Reopen the search after error analysis. Use a sanitized mechanism query, a failure case and a distant analogy."
            " Trace the original split and executable change. Count independent experiments, cost and decisions changed."
        )
    plan["decision"] = route["audit"] + " " + plan["decision"]
    if mode != "open" and data != "ready":
        job["acquisition"] = [
            "Inspect only permitted local materials. Record missing observations and access restrictions.",
            fieldwork.DOMAINS[domain],
            "Keep external acquisition outside this run.",
        ]
    job["research"] = plan
    job["budget_questions"] = allocate.questions(
        domain, purpose, time_known=budget_minutes is not None
    )
    job["allocation"] = dict(
        command="auto allocate",
        history="blind" if mode == "blind" else "bundled",
        when="For costly campaigns, ask only about unresolved constraints before scheduling.",
    )
    job["routes"] = [
        dict(
            path="native",
            when="Existing project, unsupported grader, unusual output, or a stronger custom approach",
            action="Use the original evaluator, data interfaces and prediction contract. Preserve executable code, a control, timing and immutable decisions.",
        ),
        dict(
            path="auto open",
            when="Scalar outcome, multiclass probability or grouped ranking available in aligned rows",
            action="Export a training view. Supply any predictor. Use auto research to pin a control, review evidence and compare successive proposals. Freeze before audit.",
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
    if native or (metric is not None and route["path"] == "native"):
        job["routes"] = job["routes"][:1]
    elif route["path"] == "auto open":
        job["routes"] = [job["routes"][1], job["routes"][0]]
    job["questions"] = []
    if data == "unknown":
        job["next"] = "Inspect the permitted project for a sample, labels and evaluator. Ask only if their location is unclear."
        job["questions"] = ["Which inputs and labels are available at prediction and evaluation time?"]
    elif data != "ready":
        job["questions"] = [
            "Which representative inputs and labels can be made available, and at what decision time?",
            "Which access rights, retention and acquisition costs apply?",
        ]
        job["next"] = (
            "Use allowed catalogues and local files first. Ask only for gaps that affect feasibility."
            if mode == "open"
            else job["acquisition"][0]
        )
    else:
        job["next"] = route["contract"] + " " + route["reason"]
    return job


def focus(job, probe=None, minimum=None):
    """Offer one decision without feeding a solver a portfolio of templates."""
    decision = job["decision"]
    for field in (probe, minimum):
        if field is not None and (not field.strip() or not field.isprintable()):
            raise ValueError("Provide nonempty single-line observations")
    if minimum and not probe:
        raise ValueError("Specify the proposed test for this minimum")
    if probe:
        job["probe"] = probe
        job["minimum"] = minimum
    boundary = {
        "blind": "Use permitted task material only. Freeze an independent answer before looking outside.",
        "offline": "Use permitted local evidence only.",
        "open": "Research the deciding uncertainty and a counterexample. Respect data and contest terms.",
    }[job["mode"]]
    result = dict(goal=job["topic"], contract=decision["contract"], boundary=boundary)
    if "budget_minutes" in job:
        result["budget_minutes"] = job["budget_minutes"]
    if job["data"] == "unknown":
        result["input_check"] = job["next"]
        if not probe:
            result.update(next=job["next"], questions=job["questions"])
            return result
    if job["data"] in ("missing", "thin"):
        result.update(
            next=job["acquisition"][0],
            gap=fieldwork.DOMAINS[job["domain"]],
            questions=job["questions"],
        )
        if probe:
            result["deferred"] = dict(test=probe, minimum=minimum)
    else:
        if not probe:
            result["possible_falsifier"] = decision["mechanism"]
        result.update(
            next=probe
            or "Design the strongest independent attempt from the observed failure or task structure. Keep the project's own grader.",
            check=minimum
            or "State what evidence would change the decision and the cheapest scale at which it is meaningful.",
            confirmation=decision["audit"],
        )
    return result


def scaffold(job, root, limit=None, head_file=None):
    """Offer one starting graph. Native models and alternative checks remain first-class."""
    if "budget_minutes" in job:
        if limit is not None and limit != job["budget_minutes"]:
            raise ValueError("Tracking budget differs from the task budget")
        limit = job["budget_minutes"]
    tracker.head_check(root, head_file, None, create=True)
    spec = [
        (
            "contract",
            "Objective",
            "Specify the user metric, evaluation unit, budget and forbidden information",
        ),
        (
            "inputs",
            "Data",
            "Check availability, rights and an independent evaluation boundary",
        ),
        (
            "native",
            "Independent solution",
            "Preserve an executable control and one original prediction",
        ),
        (
            "mechanism",
            "Mathematics",
            "Find an assumption that matters, then try to disprove it",
        ),
        (
            "sources",
            "Research",
            "Review allowed evidence, counterevidence and transfer conditions",
        ),
        (
            "trial",
            "Experiments",
            "Measure a change against the control on matching development units",
        ),
        (
            "audit",
            "Confirmation",
            "Evaluate a frozen decision once and record uncertainty and cost",
        ),
        (
            "delivery",
            "Delivery",
            "Reproduce the result, failure cases and limitations in the target environment",
        ),
    ]
    edges = dict(
        inputs=["contract"],
        native=["inputs"],
        mechanism=["inputs"],
        sources=["native"],
        trial=["native"],
        audit=["trial"],
        delivery=["audit"],
    )
    decision = job["decision"]
    actions = dict(
        contract=decision["contract"] + " " + decision["reason"],
        mechanism=decision["mechanism"],
        delivery=decision["delivery"],
        inputs=job["acquisition"][-2] + " " + job["research"]["discovery"],
        native=job["research"]["independent"],
        sources=job["research"]["evidence"],
        trial=job["research"]["experiment"],
        audit=decision["audit"],
    )
    if job["data"] != "ready":
        actions["inputs"] = job["acquisition"][0] + " " + actions["inputs"]
    if proposal := job.get("data_review", {}).get("hypothesis"):
        actions["inputs"] += " " + proposal["test"]
    if job["mode"] == "blind":
        actions["sources"] = (
            "Check allowed task materials only. Record exclusions without opening outside solutions."
        )
    if job["mode"] == "offline":
        actions["sources"] = (
            "Use local, permitted material only. Record gaps and competing explanations."
        )
    if "probe" in job:
        actions["mechanism"] = job["probe"]
        actions["trial"] = job["probe"] + " " + (job["minimum"] or actions["trial"])
    patch = dict(
        requires=edges,
        actions=actions,
        context={k: job[k] for k in ("topic", "domain", "mode", "data")},
    )
    if limit is not None:
        if limit <= 0:
            raise ValueError("Specify a positive tracking budget in minutes")
        patch["budget_minutes"] = limit
    rows = [dict(id=k, area=a, check=c) for k, a, c in spec]
    first = tracker.init(root, rows)
    result = tracker.revise(
        root, first["receipt"], patch, "Initialize checks from the task brief"
    )
    tracker.checkpoint(root, result, head_file)
    return {
        k: result[k] for k in ("receipt", "revision", "handoff", "remaining_minutes")
    }


def bind(cmds):
    t = cmds.add_parser(
        "brief",
        help="Start with any ML goal, including tasks outside the bundled evaluators",
    )
    t.add_argument("goal")
    t.add_argument(
        "--focus",
        action="store_true",
        help="Return one open question without listing techniques",
    )
    t.add_argument(
        "--probe",
        help="Your own discriminating test. Overrides the default mechanism prompt",
    )
    t.add_argument(
        "--minimum", help="Earliest meaningful observation for the proposed test"
    )
    t.add_argument("--intensity", choices=tuple(allocate.INTENSITIES),
                   help="Preferred allocation mode. The same active budget and delivery reserve apply.")
    t.add_argument("--purpose", choices=tuple(routes.PURPOSES), default=None)
    t.add_argument(
        "--metric", help="Exact score name. Unrecognized metrics keep their own grader."
    )
    t.add_argument(
        "--native", action="store_true", help="Keep a custom evaluator, output or split"
    )
    t.add_argument(
        "--track",
        type=Path,
        help="Create a resumable project in a new private directory",
    )
    t.add_argument(
        "--head-file", type=Path, help="Save the initial receipt outside the tracker"
    )
    t.add_argument(
        "--budget-minutes",
        type=int,
        help="Active time available for this task. Works with or without a tracker.",
    )
    t.add_argument("--data", choices=tuple(fieldwork.DATA), default=None)
    t.add_argument("--domain", choices=tuple(fieldwork.DOMAINS), default=None)
    t.add_argument("--mode", choices=("open", "blind", "offline"), default="offline")


def main(a):
    if a.head_file and not a.track:
        raise ValueError("Use --track with a receipt")
    hints = intake.hints(a.goal, domain=a.domain, purpose=a.purpose, data=a.data)
    state = hints["data"]["value"]
    job = start(
        a.goal,
        state,
        hints["domain"]["value"],
        a.mode,
        purpose=hints["purpose"]["value"],
        metric=a.metric,
        native=a.native,
        focused=a.focus,
        budget_minutes=a.budget_minutes,
    )
    view = job
    if a.focus or a.probe is not None or a.minimum is not None:
        short = focus(job, a.probe, a.minimum)
        if a.focus:
            view = short
    if a.intensity:
        policy = allocate.INTENSITIES[a.intensity]
        view["intensity"] = dict(mode=a.intensity, policy=policy,
                                 next="Apply this mode to the allocation plan with the same cap and delivery reserve.")
        job["research"]["experiment"] += " " + policy
        job["budget_questions"][1] = "Which metric and minimum gain matter?"
        job["allocation"]["mode"] = a.intensity
    view["intake"] = hints
    view["input_policy"] = "Suggestions only. Verify inputs, labels, rights and metric before fitting. Explicit options override guesses."
    if a.track:
        view["progress"] = scaffold(job, a.track, head_file=a.head_file)
    print(json.dumps(view, ensure_ascii=False, indent=2))
