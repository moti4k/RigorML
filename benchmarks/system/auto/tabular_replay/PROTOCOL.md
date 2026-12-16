# Do many nearly identical candidates help a binary ranking task?

Freeze before scoring. The TabRepo November 2023 prediction release supplies the fits. Intersect its 244-task metadata with the exact OpenML task IDs in AMLB suite 271. Take every binary task under 8,000 rows with all three prediction metadata files available, in task ID order. Keep the 21 tasks including the eight dataset IDs also present in our LCBench archive. Report the other 13 separately as a sensitivity check. All are retrospective. No claim of unseen tasks, optima, official AMLB timing, or agent performance.

Use repeat zero, folds 0, 1, 2. Verify row identifiers and order against the OpenML split before each use. Reject non-finite probability arrays, ambiguous IDs, malformed types, missing folds and unmatched score records. Use all valid configurations present in each fold. Train on archived out-of-fold predictions only. Seal the entire allocation panel before fetching test files or checking the published error table. Use test once, with ROC AUC (midranks for ties) as the sole endpoint. Do not select hyperparameters or change the panel after scoring. If alignment fails, investigate and log it. Do not silently drop tasks.

Compare the following on identical rows. Break score ties by model name.

1. The single best validation AUC across the entire bank.
2. Equal weights on the ten best configurations.
3. Equal weights on the best in each model family.
4. Greedy ensemble selection with replacement, 20 additions over the family winners, retain the first best prefix.
5. The existing RigorML penalized log loss stack over those same winners.
6. Equal family votes after averaging the five best distinct forecasts per family (or all when fewer).
7. A new simplex stack on those smoothed votes. Minimize the mean squared shortfall from a fixed positive-minus-negative probability difference of one, plus a quadratic penalty scaled by inverse minority count. Use exact pair moments. Also test the same weights algorithm on unsmoothed winners.

The primary contrast is 7 (smoothed) vs 1. Separately compare against 2–6 and unsmoothed 7. First average the three AUCs within a task. Report paired task differences, mean, median, signs with tolerance 1e-10, worst cases, and percentile intervals with 20,000 task bootstraps (seed 5101). Use two-sided exact sign tests, Holm over all seven contrasts. The interval assumes exchangeable tasks and ignores model-training uncertainty. No default change unless there is a positive lower bound and adjusted p below 0.05 against both 1 and 5, followed by replication on a new panel. Always preserve the single-model option and report inference size.

Resource target under 30 minutes per pass, one numerical thread, temporary files in RAM, no training or inference service. Count downloads, choices and grading separately. The shared upstream cost of fitting the bank is excluded. Fitting the bank for a new user is a separate decision.
