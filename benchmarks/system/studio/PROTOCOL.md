# Conditional direction across weeks

Use [Vincent Grégoire’s public dataset](https://huggingface.co/datasets/vgregoire/polymarket-users) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The transformation aggregates the taker side by account and second, drops mixed seconds and exports summary statistics only. [Version and transformation](../flow_replay.py) · [Daily digests](partitions.json).

1. Build two cohorts independently on November 3–5 and 10–12, 2025. Keep the 30 most active accounts in each three-day period. A cohort can overlap its predecessor. Identities never enter the estimator.
2. On each of the next four days use 96 fixed decision times, past observations at least 60 seconds old and a 15-minute label window. Predict buy probability **conditional on an unambiguous trade in the window**. This population is known after the fact. No participation, trading performance or wallet identification is evaluated.
3. Fit on November 6–8. Select minimum row-weighted log loss on November 9 among running frequency, the existing sign logistic regression, a fixed histogram tree and the same tree with event-versus-wall-clock contrasts. The paired tree comparison isolates the proposed representation. Favor the earlier entry on a tie. Save a receipt before scoring the later week.
4. Refit on November 6–9, freeze parameters and evaluate November 13–16 once. Observable history may update after the delay. Report Brier score and all four daily log losses. Four dependent days do not support a reliable long-run conclusion. The earlier week has been used in prior research.

## Scheduled participation and side

This is a follow-up on the same two weeks. We retain the cohort construction, aggregated events, 60-second history delay and forecast times above. For each of the 30 accounts we now score all 384 windows per week, including those with no clear event. The target is 0 for no unambiguous event or 1 for a first sell or 2 for a first buy in `[t, t + 900 seconds)`. Features can use timestamps through `t − 60 seconds`. A mixed second that was removed in preprocessing cannot establish inactivity on the underlying exchange.

1. Estimate a frequency prior, a three-feature logistic model, a full logistic model and a fixed 64-stage histogram classifier on November 6–8. Select minimum multiclass log loss on November 9, using the listed order to break ties. Binary activity is a secondary measure. The 64-step curve is diagnostic only.
2. Save the input digests, code digest, development scores, prediction hashes and choice. Supply this SHA256 back to the grading step. The grading step must reproduce the development decision.
3. Refit all four recipes on November 6–9 and evaluate November 13–16 with the original choice flagged. Report window-weighted and daily log losses. Do not select again from these outcomes.
4. The later week has already appeared in the conditional experiment. Calendar effects, dependent events and repeated accounts limit generalization. The experiment contains no entries, fills, fees or realized P&L.

[Code](participation.py) · [Observed results](participation.json)
