# When does a small experiment deserve a vote?

[Research planning](ALLOCATION.md) · [19 time-series tasks](benchmarks/system/auto/fidelity/README.md) · [Screen implementation](ml_system/auto/fidelity.py)

A tiny run can reveal a broken join in five seconds. It may say very little about which network will win tomorrow. Give each hypothesis a test that can actually refute it. Keep the existing solution available throughout.

## Choose a first experiment

1. **Check feasibility cheaply.** Reproduce the baseline and metric. Test leakage, data availability, numerical behavior, state resets, memory, throughput and checkpoint restoration. A failure invalidates this implementation. Fix it before judging quality.
2. **Name what has to happen first.** Specify the baseline, a single change, the mechanism, a meaningful improvement, the smallest valid experiment and the main way a shortcut could reverse the ranking. State what could make the idea fail. Keep the production metric, inference limits and an independent final evaluation fixed.
3. **Choose a budget axis.** Keep coverage when cutting steps. Keep the intended learning schedule when changing data. For an exact continuation use the original schedule prefix. A re-scaled mini-schedule tests a different recipe. Record unique training groups, passes, context, effective batch, steps, seeds, clock time, peak memory and actual cost.
4. **Protect a serious comparison.** Budget the control and challenger through the first informative horizon before spending the rest. Reserve a later evaluation and the cost of delivery. Use `required` for a job that must run, pricing the entire comparison if it needs a guarantee. A conditional future job does not reserve its cost today.
5. **Distinguish two gaps.** Is the candidate improving over its previous checkpoint? Is it gaining on a matched control trained at the same budget? Inspect both curves. A noisy crossover, a promising slope or a complementary error justifies more information when the decision is valuable. None proves a final win.
6. **Buy the missing information.** If the issue is undertraining, continue. If the limiting uncertainty is the split, repeat on fresh groups or later windows. If the target is rare, increase representative coverage. If an ensemble is the objective, measure its incremental out-of-fold gain. A solo ranking cannot answer that question.

| Hypothesis | Cheap check | Earliest informative comparison |
|---|---|---|
| A feature leaks future events | Change future rows, replay prefixes and inspect availability times | Full feature construction plus a matched ablation on untouched groups |
| A tabular transform reduces variance | Inspect support, counts and a regularized reference | Preserve rare levels and missingness. Refit preprocessing within each split. |
| A recurrent model exploits long context | Reset and state parity, gradients, throughput | Retain complete context, burn-in and enough updates past warm-up. Compare shortened context on the same sequences. |
| Unfreezing a backbone matters | Verify trainable parameters and memory | Train both arms through unfreezing and adaptation. Keep evaluation preprocessing identical. |
| A market signal survives costs | Check timestamps, executable prices and fee versions | Preserve event order, later sessions, distinct regimes, latency and independent opportunities. Include no action and delayed replay. |
| A simple model scales predictably | Fit nested group fractions and record learning curves | Check the presumed ordering on a larger fraction, especially on rare subgroups. Linear parameters do not imply linear learning curves. |

For a large, unfamiliar search, preselect a small, representative set of **complete** comparisons, including a slow or unusual mechanism. Keep an independently sampled fraction of weak starters through the target horizon when possible. This helps detect missed winners. Training only the survivors creates missing outcomes precisely where the rule needs checking. Record incomplete races separately. Never manufacture final scores for them. If a necessary test cannot fit, report it as deferred and say how much more time or data it needs.

**Changing context can change the winner.** [Replay a short and a long forecast](TIMECHECK.md) on identical origins. Compare the retained candidates with the entire menu. Report the cost of a miss relative to a useful improvement, plus the error of the actual early choice. Keep using full comparisons on a sample of new tasks so that methods dropped early can still supply evidence.

On [eight small regression tasks](benchmarks/system/auto/regimes/README.md), keeping two of four models at step 4 dropped the final development winner on five tasks. At step 16 it still dropped three. At 48 it retained all eight. These checkpoints mix trees, boosting stages and neural epochs. They do not represent equal cost or a universal stopping rule. Keep a complete trajectory for each distinct mechanism before adopting a shortcut.

## Which of the surviving models should continue first?

Use [a saved forecast and review](HORIZON.md) to check the historical prediction against the validation leader and measure the price of extra information. A ranking does not authorize pruning.

## Replay a real example

From a checkout, Python alone suffices. This reads the two-seed averages from the development splits, using only the early losses for the target. It schedules illustrative jobs without starting training.

```bash
d=$(mktemp -d)
python -m benchmarks.system.auto.fidelity.example "$d"
python -m rigorml auto fidelity "$d/pilot.json" > "$d/decision.json"
pin=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt"])' "$d/decision.json")
python -m rigorml auto allocate "$d/plan.json" --screen "$d/pilot.json" --screen-sha "$pin"
```

The first nine tasks had **zero** serious misses keeping two of eight after 16 updates. With seven pre-counted comparisons and six possible cutoffs the conservative upper limit is **52.7%**. The requested tolerance is 10%. The command returns `risk-unresolved` and keeps all eight eligible. In an exploratory check on the ten other tasks this shortcut dropped four eventual development winners. Three drops cost more than 0.005 log loss. The example was designed after observing the curves.

## Bring your own curves

Use the [example generator](benchmarks/system/auto/fidelity/example.py) as a template. Set the thresholds and candidate list before reviewing outcomes.

- `context` holds the target family, domain, metric, direction (`min` or `max`), baseline and optional fit-only traits. Set `panel` to `development`. Provide the digest of the data and split in `split_sha256`. Exclude related sources explicitly in `exclude`. Only use information allowed by the task.
- `scope` repeats domain, metric, direction and baseline. Its `design` identifies the versioned trainer, population, preprocessing, validation protocol, seed aggregation, schedule, unit of work and final budget definition. Match `pilot_units`, `target_units` and `data_fraction` exactly. Use a fresh design for changes to context length, target data volume or recipes. Fix all other axes. An ID is an assertion by the experimenter. Retain the underlying manifests.
- `pilot` maps 2–128 method IDs to finite scores. Give `history` complete paired `pilot` and `final` development maps on the same methods and splits, with family, scope, panel and digest. Combine seeds on the same split by a fixed rule first. Use the same rule for every task. A family counts once, with its worst split. Known aliases are grouped. A different scope, excluded family, current family or current split contributes no evidence. Partial matched maps raise an error. Historical win rates from unrelated trials are insufficient.
- Set `margin` in **absolute metric units**, `max_miss` as the acceptable rate of losing more than that margin, `confidence` (default 0.95), `minimum_keep` (default 1), and `looks` as the number of planned candidate screens, including alternative pilot scales. `blockers` is a list of unresolved coverage or training issues that prevent all score-based pruning. `protect` maps individual method IDs to reasons to continue. Ties at the cutoff advance together.
- The report lists each cutoff, missed families, the upper limit and a recommendation. Pass the original input and its printed SHA256 to the allocator. Include the same input on subsequent waves. A new review can start a new plan with remaining time and unspent branch limits. Hold the screen fixed within a version. Blind and manual campaigns bypass historical screening. Only unique matches to candidate method and baseline are accepted. Required jobs and prerequisites survive a pause recommendation. Review `screen.defer_ids` and `skipped` to distinguish a pause from an ordinary budget deferral.

## Statistical scope

For each feasible top-k cutoff replay the early ranking. Count a miss if the best full-budget survivor trails the full-budget winner by more than the chosen margin. Compute a one-sided exact binomial upper limit for that rate at tail probability `(1 − confidence) / (number of cutoffs × looks)`. Take the smallest supported k. Protect current exceptions after calibration, so an exception cannot make the historical rule look safer.

This assumes independent, comparable task families and predeclared choices. It cannot certify transfer to a new domain, repair selection of convenient histories, or guarantee a particular outcome. For sequential cuts, replay the whole proposed survivor path on prior data or re-evaluate the **original complete menu**. Skipping missing finalists invalidates the comparison. Include all planned looks and split the allowed cumulative miss rate across stages if controlling the probability of any miss. The confidence adjustment concerns uncertainty about rates. It does not itself control cumulative misses. With sparse or shifted evidence keep this advisory and budget directly for informative runs.

The design draws on [Hyperband](https://arxiv.org/abs/1603.06560) for varying initial budgets, [Freeze-Thaw](https://arxiv.org/abs/1406.3896) for revisiting paused candidates, [Viering and Loog](https://arxiv.org/abs/2103.10948) for irregular data-size curves and [Egelé et al.](https://arxiv.org/abs/2307.15422) for testing how early useful rankings appear. The empirical screen here uses complete paired curves and a conservative binomial bound. It makes no Bayesian extrapolation.
