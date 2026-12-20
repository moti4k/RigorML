"""Policy for an individual decision. Model capabilities come from the user's catalog."""

LEVELS = ("low", "medium", "high", "xhigh", "max", "ultra")
PRIORITIES = ("quality", "balanced", "fast")
# Planning estimates, never output caps. Count cache hits as input.
OUTPUT = dict(zip(LEVELS, (1800, 3600, 7200, 12000, 20000, 32000)))
TIMEOUT = dict(zip(LEVELS, (240, 300, 600, 900, 1200, 1800)))
OVERHEAD = 10000
REPLY_BYTES = 3072


def capabilities(raw):
    """Keep only model IDs and bounded reasoning levels from 'codex debug models'."""
    result = {}
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), list):
        raise ValueError("Expected the JSON output of codex debug models")
    for item in raw["models"]:
        if not isinstance(item, dict):
            raise ValueError("Invalid catalog row")
        name = item.get("slug")
        if item.get("visibility", "list") != "list":
            continue
        if not isinstance(name, str) or not name.strip() or name in result:
            raise ValueError("Missing or repeated catalog model")
        levels = item.get("supported_reasoning_levels", [])
        if not isinstance(levels, list) or not all(isinstance(x, dict) for x in levels):
            raise ValueError("Invalid reasoning levels")
        result[name] = [k for k in LEVELS if any(x.get("effort") == k for x in levels)]
    return result


def preferred(priority, role, signals):
    risks = set(signals) - {"routine"}
    if role == "reader":
        return "medium" if priority == "quality" else "low"
    if not risks and signals and role == "solver":
        return "medium" if priority == "quality" else "low"
    if priority == "fast":
        return "high" if risks and role in ("lead", "critic") else "medium"
    if priority == "balanced":
        return (
            "high"
            if role == "lead" or (risks and role in ("solver", "critic"))
            else "medium"
        )
    # Extra effort can reconcile competing explanations. A single sign of
    # novelty or drift alone calls for evidence before escalating to max.
    if role == "lead" and len(risks) >= 2 and risks & {"stalled", "conflict", "novel"}:
        return "max"
    if role == "critic" and {"conflict", "fragile"} <= risks:
        return "max"
    if risks and role in ("lead", "critic", "solver"):
        return "xhigh"
    if role == "specialist" and "novel" in risks:
        return "xhigh"
    return "high"


def resolve(role, signals, priority, model, reasoning, override, catalog):
    name = override.get("model", model)
    explicit = override.get("reasoning", reasoning)
    desired = preferred(priority, role, signals) if explicit == "auto" else explicit
    allowed = LEVELS[:3] if explicit == "auto" else LEVELS
    if catalog is not None:
        if not name or not catalog.get(name):
            raise ValueError(
                f"{role} needs a named model with supported levels in the catalog"
            )
        allowed = catalog[name]
    if explicit != "auto" and desired not in allowed:
        raise ValueError(
            f"{name} does not advertise requested effort {desired} for {role}"
        )
    if desired in allowed:
        return dict(model=name, reasoning=desired), None
    lower = [k for k in LEVELS[: LEVELS.index(desired)] if k in allowed]
    level = lower[-1] if lower else allowed[0]
    reason = (
        "check the catalog to enable automatic escalation"
        if catalog is None
        else "catalog support"
    )
    return (
        dict(model=name, reasoning=level),
        f"{role} requested automatically at {desired}, planned at {level} ({reason})",
    )
