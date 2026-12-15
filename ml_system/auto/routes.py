"""Lightweight decision support. Native projects keep their own grader and models."""

PURPOSES = {
    "general": (
        "Identify the decision, independent unit, metric direction and available budget.",
        "Check whether the gain survives new units under the actual constraints.",
        "Reproduce the chosen result with inputs, costs, failure examples and limitations.",
    ),
    "competition": (
        "Reproduce the official scorer on a sample submission. Check eligibility, information cutoff and quotas.",
        "Freeze the recipe before the final split. Measure fold reversals and keep leaderboard feedback in development.",
        "Replay the submission in the required environment. Record schema, size, latency and digest.",
    ),
    "production": (
        "Record the incumbent, error costs, latency and memory limits. Define a rollback threshold.",
        "Compare with the incumbent on future or unseen entities. Check drift, subgroup harm and tail latency.",
        "Prepare a shadow evaluation, monitoring thresholds and rollback test. Deployment requires separate approval.",
    ),
    "research": (
        "Define the estimand, strongest control, falsifier and one independent replication unit.",
        "Run the matched ablation on fresh units. Separate exploratory changes from replication and report uncertainty.",
        "Publish locally the frozen protocol, data provenance, code, seeds, costs and negative results.",
    ),
}

# The CLI works in a bare checkout. Integration tests exercise these contracts with the real design.
METRICS = {
    "log_loss": ("classification", "lower", "class probabilities"),
    "brier": ("classification", "lower", "class probabilities"),
    "accuracy": ("classification", "higher", "class probabilities"),
    "rmse": ("regression", "lower", "one value"),
    "mae": ("regression", "lower", "one value"),
    "ndcg10": ("regression", "higher", "one score per candidate in a complete query"),
}

CHALLENGE = {
    "general": "Test whether the gain survives grouping near duplicates and removing a strong proxy.",
    "series": "Measure a seasonal control at multiple origins. Delay the strongest input by its publication lag.",
    "vision": "Test whether a background-only or device-only baseline explains the gain on new subjects.",
    "text": "Compare against lexical overlap after holding out document origins and duplicate templates.",
    "retrieval": "Separate candidate recall from reranking gain. Keep missing relevant items in the denominator.",
    "market": "Replay no action and a delayed control with receipt times, fill uncertainty, fees and adverse selection. Simulate only.",
}


def decide(domain, purpose, metric, native):
    if purpose not in PURPOSES:
        raise ValueError("Choose a supported purpose")
    if metric is not None:
        if not isinstance(metric, str) or not metric.strip() or not metric.isprintable():
            raise ValueError("Use a single-line metric name")
        metric = metric.strip()
    contract, audit, delivery = PURPOSES[purpose]
    action = f"{purpose.capitalize()} · {metric or 'metric to define'}. {contract}"
    result = dict(
        purpose=purpose,
        metric=metric,
        path="native",
        mechanism=CHALLENGE[domain],
        contract=action,
        audit=audit,
        delivery=delivery,
        evidence=[
            "grader and version",
            "split or evaluation units",
            "control and trial outputs",
            "cost and uncertainty",
        ],
    )
    if domain == "market":
        result.update(
            contract=action
            + " Specify decision and receipt clocks, eligible actions and execution costs.",
            audit=audit + " Report out-of-period net outcomes against no action under worse costs.",
            delivery="Deliver a historical replay with assumptions and unresolved execution risks. Simulate only.",
        )
    if (
        native
        or domain == "market"
        or metric not in METRICS
        or (metric == "ndcg10" and domain == "series")
    ):
        return dict(
            **result,
            reason="Keep the project's evaluator and exact output format. Test it on a known case.",
        )
    task, direction, output = METRICS[metric]
    hints = dict(task=task, metric=metric)
    if metric == "ndcg10":
        hints.update(split="group")
        card_domain = "ranking"
        boundary = "Keep whole queries together. Specify the group column and verify tie handling."
    elif domain == "series":
        hints.update(split="time")
        card_domain = "forecast"
        boundary = (
            "Supply a time column and purge overlapping label horizons. Validate at later origins."
        )
    else:
        card_domain = {"vision": "image"}.get(domain, domain)
        boundary = (
            "Choose group, time or iid from the sampling process. Check repeated entities first."
        )
    result.update(
        path="auto open",
        reason=f"Use aligned predictions with {output} if the split and metric match exactly. Otherwise use the native grader.",
        direction=direction,
        boundary=boundary,
        card_fields=dict(
            purpose="research" if purpose == "general" else purpose,
            domain=card_domain,
            contract=hints,
        ),
        contract=action + f" Verify that {direction} is better. " + boundary,
    )
    return result
