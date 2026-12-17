# Can an unsuccessful model help decide which errors to correct?

We use previously authored [programs](../archive30/authors.json) from commit 3066ecf. This tests the information available to two fixed decision rules. No agent is prompted again. A future agent experiment would need separately isolated conversations and equal author budgets.

## Population and boundary

[Public UCR archives](https://www.timeseriesclassification.com/) with [file hashes](hashes.txt). This convenience sample was checked against earlier benchmarks before model fitting. The first 18 requests overlapped 16 previous tasks outside the auto directory. We checked four additional names. Split by exact name anywhere under benchmarks at the base version. This is a conservative exposure check that cannot detect aliases, related families, or model pretraining.

- Separate follow-up group by name: FaceAll, Lightning7, InsectEPGSmallTrain, PigArtPressure, EOGVerticalSignal, SemgHandSubjectCh2.
- All others belong to the historical group.
- Require finite dense training sequences of length at least 12 and at least three examples per class. This excludes ECG5000 and PigArtPressure from the two groups respectively. No replacements. Keep the official TRAIN and TEST boundary. Report exact input repeats separately. Do not infer independence of people or time periods.
- Three stratified training folds shuffled with seed 7201. Where exact training vectors repeat, keep them together using stratified group folds. Freeze choices across both groups before scoring any TEST predictions.

## Fixed intervention

1. Recover two old programs, plain and minimal. The one with more correct out-of-fold predictions is the incumbent. Break ties in favor of plain. The other is the rejected alternative. Both arms can investigate the same new program, analogy.
2. **Winner only** sees the incumbent and new program. Replace the incumbent when corrections b exceed regressions w and (b − w)² > b + w on the training folds. This heuristic supplies no statistical guarantee.
3. **History** also sees the rejected predictions. Try one additional decision using the same fitted programs. Start from the winner-only decision. If the other two programs agree against it, take their label. Otherwise keep its prediction. Use this rule only if it clears the same threshold against the winner-only decision. This tests a majority rule on disagreements with a conservative fallback. It costs an additional prediction at deployment when active.
4. Also report the independent plain program, incumbent and unconditional majority as controls. An unavailable program cannot replace a working one. If any fit fails, report it and count the task as a zero for all policies to avoid comparisons on different populations. No tuning. A single Linux worker with one core, 3 GiB, 15 CPU seconds and 25 wall seconds per fit, including Python startup. Three programs times four fits per eligible task. Share the fits and report physical worker CPU and incremental deployment needs separately.
5. Primary outcome is history minus winner-only test accuracy, one vote per task. Report both groups separately, all changes, loss cases, a descriptive paired task bootstrap (10,000 resamples, seed 7201) and sensitivity excluding exact train matches. A default would require a positive interval lower endpoint in both groups, no loss exceeding 0.02 and an independent replication. This experiment alone cannot enable a default. Stored labels, model outputs and paths stay local.
