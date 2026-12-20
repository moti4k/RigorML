# Follow-up on familiar development data

The following design was recorded before computing these new comparisons. Earlier aggregate scores, some race outcomes and the delays without refitting were known. All conclusions are exploratory. Keep every acceptance split closed.

## Which delay matters?

Use the [previous four-model panels](study.py) on UCI 275, 374 and 560. At each of the same 64 origins withhold the last 0, 1, 24 or 96 hours of targets. Apply the clock at every training origin and exclude labels that have not arrived. Use only fully resolved periods to update choices or blend weights. The primary panel forecasts 24 hours at once. Omit the separate early-update experiment.

Replay the immediate fits while delaying only their block scores by 0, 1, 1 or 4 days respectively. Keep the same pilot of eight days and identical 56-day evaluation masks. Compare fixed, expanding and latest-eight leaders in panel order, the equal Ridge and histogram blend, and pooled projection with and without clipping daily weights before aggregation. Verify zero-delay parity. Report relative RMSE changes against the selector-only treatment, leader changes and switch counts. A 1% difference is a diagnostic flag in this study. Delete each possible week from evaluation without changing decisions or training. Never use these results to promote a default.

## If we can finish only two runs

Use the full-fit development traces from [the earlier training study](../fidelity/README.md) with two seeds per task. Read only the pinned short and long development curves. Treat the following blocks as possible related sources. Grouping is a conservative exclusion choice.

- ECG200, MedicalImages, DistalPhalanxOutlineCorrect
- CricketX, UWaveGestureLibraryX
- SyntheticControl, TwoPatterns
- Wafer, FordA, ChlorineConcentration, ElectricDevices, Trace, Earthquakes
- OSULeaf, SwedishLeaf, Fish, Yoga, Ham, Strawberry

For each target, remove its entire block from history. After 64 updates for each of eight recipes use the 16 and 64 scores only. Repeat at 256 using 64 and 256. Choose two to finish at 1,024. Score only the terminal development log loss. Report the relative loss versus the best of eight at that endpoint. A miss exceeds 1%. Average seeds within each task. Report paired wins, losses, ties, median, worst task, change after removing one task and estimated fit CPU. Count full pilots plus continuation for the two finalists. Historical CPU prefixes and endpoints came from different runs. Count both budgets separately.

Controls are the top two current scores, the leader plus the fastest relative improvement, and a pair selected solely by mean rank of its better historical endpoint. For the proposal, keep the current leader. Compare races by mean absolute difference of normalized ranks at the second checkpoint plus mean absolute difference of normalized rank movements from the first. Tied ranks use midpoints, normalized by number of methods minus one. Average distance and endpoint regret across seeds first. Each task contributes weight `1 / (1 + distance)`. Choose the partner minimizing weighted historical relative regret of the better member of the pair. Break exact ties by method name. Include the same partner rule without similarity weighting to isolate its contribution.

Never use a current endpoint for selection. The minimum bar to consider another trial is fewer material misses, lower mean regret and no increase of worst task versus the top two at **both** pilots. Keep advice optional even if the bar is met. Equal slots do not imply equal cost. Preserve all failed and unfavorable comparisons.

## Partial-day follow-up

This secondary design followed observation of the one-hour results. The old daily lag uses the last available day for the final forecast hour across every lead. Change that daily lookup per lead and independently allow observed targets from an incomplete final training window. Cross both switches at 1 and 12 hours on the same three datasets. Freeze the weekly anchors, other features, learner settings, complete-period feedback and 56-day evaluation. The primary metric is pooled RMSE for the fixed 50/50 Ridge and histogram blend. Inspect component scores, missing counts, interactions and seven-day block deletions. Require the previous one-hour control to reproduce. Confirm identical features and labels at 0 and 24 hours as negative controls. To justify another general confirmation trial, the per-lead lookup alone must improve at least two of three tasks at both delays and lose no more than 1% on any. No automatic promotion.

## Exploratory component check

After examining all six cases we saw Ridge improve in all six while the tree improved in three. Fix a Ridge-only change as a proposed compromise. Compare both components and the four 50/50 blends with either, both or neither using lead-specific lags. Recompute the original 56 days and the 32 days immediately before the 64-day study. The earlier period was already part of the training histories, so this is a retrospective check. No tuning or promotion.
