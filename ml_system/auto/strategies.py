"""Research prompts are optional lenses, not restrictions on the candidate model."""

LENSES = {
    "independent": "Develop your strongest standalone solution. No hints from other methods.",
    "principles": "Start from a plausible data-generating process. Exploit what is observed and what must remain unknown at decision time.",
    "evidence": "Try to transfer an evidenced mechanism, changing it if its assumptions fail. Identify the decisive comparison.",
    "contrarian": "Find a plausible reason the intuitive solution fails. Test an opposing assumption.",
    "analogy": "Transfer an operation from another field. Relate its variables to observable quantities and remove the extra mechanism in a control.",
    "mathematics": "Derive a representation or estimator from the loss, symmetries or conditional distribution. State a falsifying observation.",
    "failure": "Use a development failure or a fit-only residual pattern to propose a correction. Identify the subgroup that should benefit.",
    "reproduction": "Implement the closest feasible reference mechanism. State departures from its data and target.",
    "evolution": "Cross two distinct mechanisms and preserve the stronger parent for a matched ablation.",
}
