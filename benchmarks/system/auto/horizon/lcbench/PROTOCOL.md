# Does adding complete development histories help the next task?

After the time-series transfer study, register a different domain. Use the published [LCBench](https://github.com/automl/LCBench) lightweight archive [11662422 v1](https://doi.org/10.6084/m9.figshare.11662422.v1). Retrospective replay only. The stored training and validation records and test scores share a file. Check file integrity, project validation and timing records into a separate file, and run selection on this projection alone. The raw archive stays private. Freeze selections and source hashes before computing test comparisons. No official benchmark entry or retraining.

## Units

Use all 35 datasets and the same 2,000 distinct Auto-PyTorch configurations on each. Check the configuration hashes at each ID. Sort task names by SHA256 of `rigor31/` plus name. The first ten seed the history. Evaluate the next 25 in order. Never use the current task's completed outcomes in its own forecast or let test scores enter history. Partition IDs in SHA256 order of `menu31/` plus decimal ID into 125 independent menus of 16 configurations with no ID repeated. A menu is an experimental unit within a dataset. It gets no separate vote in the final uncertainty estimate.

Use balanced accuracy, higher is better, on the [0,1] scale. Read the recorded epoch indices 2, 8, 25 and 50. Ignore epochs 0 and 51. Give all 16 candidates 8 epochs, then exactly two another 42 each. This equals 212 nominal training epochs. Actual runtimes can differ. Estimate compute from archived cumulative times. Record any invalid logs before analysis. Never impute missing scores.

## Five frozen choices

1. **Rank** continues the two best validation scores at epoch 8.
2. **Fixed** uses the first two choices of `auto horizon` with only the first ten tasks.
3. **Growing** uses the same forecast with every complete past task added by `horizon-review`. Feedback is available only in an archive with all arms eventually observed. Include the price of collecting complete feedback separately from the 212-epoch replay. Never infer a deployable cost saving from this idealized feedback.
4. **Anchor** retains the leader at 8, then the best remaining choice from Growing.
5. **Fixed anchor** retains the same leader and uses Fixed for the other place.

Use deterministic method ID tie breaks. In every case preserve the best validation checkpoint among **all** reached checkpoints, breaking ties by method ID then earliest step. The forecast target is a validation improvement greater than 0.005 over the best available pilot. Forecasts use observed time through 8 and validation scores at 2 and 8 only. Compute Brier scores across all actions, with no class reweighting.

## Decision

Primary comparison is Growing minus Fixed in test balanced accuracy. Second comparison is Anchor minus Rank. Also report Growing versus Rank and Anchor versus Fixed anchor to isolate the contribution of accumulated history. Average over menus before averaging over tasks. Report task wins, ties, losses and paired task bootstrap intervals (10,000 resamples, seed 3121). Use two-sided 97.5% intervals for the two planned comparisons. Treat all other contrasts as descriptive. Shared historical tasks and a single order limit uncertainty claims.

Recommend further replication of history updates only if the primary lower bound is positive, Brier improves against Fixed, Growing beats Rank on average and no task loses more than 0.01 against Rank. The anchored alternative needs its own positive lower bound and no regression above 0.01 versus Rank. All policies remain in shadow mode pending genuinely independent trials.
