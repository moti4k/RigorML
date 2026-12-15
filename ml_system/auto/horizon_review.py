"""Score a saved continuation forecast and build a separate, versioned development archive."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from ..idea_memory import fingerprint
from . import horizon, seal
from .fidelity import _exact


def review(pilot, archive, decision, observation):
    """Use complete development outcomes including the methods that would have been dropped."""
    expected = horizon.estimate(pilot, archive)
    if fingerprint(decision) != fingerprint(expected):
        raise ValueError("Forecast does not match the pilot and previous archive")
    _exact(observation, {"scope", "race"})
    scope = pilot["scope"]
    if fingerprint(observation["scope"]) != fingerprint(scope):
        raise ValueError("Mismatched observation scope")
    row = observation["race"]
    _exact(row, horizon.FIELDS)
    for key in horizon.FIELDS - {"scores"}:
        if fingerprint(row[key]) != fingerprint(pilot[key]):
            raise ValueError(
                "A different family, split, unit, panel or seed was supplied"
            )
    direction = 1 if scope["direction"] == "min" else -1
    traces = horizon._trace(row, pilot["scores"], len(scope["stages"]), direction)
    if any(v[:2] != pilot["scores"][k] for k, v in row["scores"].items()):
        raise ValueError("The observed trajectory replaced the pilot prefix")

    # The forecast skipped its own family and blocked rows. Validate those rows too
    # before extending the collection. A repeated split must stay with one family.
    aliases = horizon._aliases(row["family"])
    for other in archive["races"]:
        horizon._trace(other, pilot["scores"], len(scope["stages"]), direction)
        if other["family"] != row["family"] and (
            other["split_sha256"] == row["split_sha256"]
            or aliases.intersection(horizon._aliases(other["family"]))
        ):
            raise ValueError("Conflicting family name for this split or alias")
        if (row["split_sha256"], row["seed"]) == (other["split_sha256"], other["seed"]):
            raise ValueError("This split and seed are already present")
    gains = {k: g for k, (_, g) in traces.items()}
    realized = {k: g > scope["margin"] for k, g in gains.items()}
    order = decision["order"]
    brier = None
    shortfall = None
    if order:
        forecasts = decision["forecasts"]
        brier = {
            field: fmean(
                (forecasts[k][field] - realized[k]) ** 2 for k in sorted(realized)
            )
            for field in ("estimated_rate", "historical_rate")
        }
        shortfall = max(gains.values()) - gains[order[0]]
    updated = dict(archive, races=[*archive["races"], row])
    summary = dict(
        mode="shadow",
        previous=decision["history_sha256"],
        forecast=fingerprint(decision),
        observed=fingerprint(observation),
        realized=realized,
        normalized_gain=gains,
        first_choice_shortfall=shortfall,
        brier=brier,
        rows=len(updated["races"]),
    )
    return summary, updated


def bind(cmds):
    p = cmds.add_parser("horizon-review", help=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--expect", required=True)
    p.add_argument("--decision", type=Path, required=True)
    p.add_argument("--decision-sha", required=True)
    p.add_argument("--observed", type=Path, required=True)
    p.add_argument(
        "--save", type=Path, help="New file for the next archive. Omit for report only."
    )


def main(args):
    record = args.observed.read_bytes()
    report, updated = review(
        json.loads(args.pilot.read_bytes()),
        seal.load(args.history, args.expect),
        seal.load(args.decision, args.decision_sha),
        json.loads(record),
    )
    report.update(
        history_receipt=args.expect,
        decision_receipt=args.decision_sha,
        observed_receipt=sha256(record).hexdigest(),
    )
    if args.save:
        report["next_receipt"] = seal.save(args.save, updated)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
