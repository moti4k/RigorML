# Which decisions benefit from a better forecast?

Run the [fictional paired example](paired.csv) from the checkout with the research environment active.

```sh
python -m rigorml auto forecast-value benchmarks/system/auto/forecast_value/paired.csv --kind binary
```

The candidate reduces average Brier loss by **0.03326**. Some threshold ranges still prefer the reference. Averaging the candidate with its relabeled prediction **increases** loss by 0.00555 relative to the original. The missing date remains a gap. This example tests interpretation only.

## Build the file

Supply one unique ID per evaluated decision, its calendar date in YYYY-MM-DD form, target, reference prediction, candidate prediction and optionally the same candidate evaluated on swapped inputs. Use this exact header and drop the final column if the symmetry is unavailable.

```csv
id,date,target,reference,candidate,swapped
```

Choose `--kind binary` for 0/1 outcomes and probabilities or `--kind signed` for real targets and predictions scored by mean squared error. The optional `--expect` argument pins the SHA256 of the entire CSV. Output contains aggregate statistics and the file hash.

Use identical test examples, availability cutoffs and target definitions. Preserve the full coverage and abstention counts separately. Compute predictions outside the fit, with preprocessing and calibration confined to earlier data. Keep related observations in the same split. Aggregate dates on one explicit calendar. The tool cannot infer which forecasts were fit on future outcomes.

## Where does the gain come from?

Append an optional final column named `group` to either header, for example `id,date,target,reference,candidate,group`. Supply a nonempty label for every row, including unavailable regimes. Choose a small set of groups known at decision time, such as agreement between two sources. Avoid IDs and free text. Group labels appear in the report.

For the original candidate, `contribution` equals the within-group loss difference times its row fraction. These contributions sum to the overall loss difference. `without_group` is the result on the remaining rows with predictions fixed. It is absent as a number when there is only one group. Compare direction, daily sensitivity and row counts. A rare regime can explain the entire gain. If the denominator is near zero, report the contributions directly rather than percentages. To evaluate the swapped projection by group, supply the projected predictions as a separate candidate.

## Read the result

- **Negative delta favors the candidate.** Compare row-weighted gain, equal-day gain, days won, and the range after dropping one complete date. Repeated observations from a busy day should not imply many independent experiments.
- **Decision thresholds.** For a decision at probability threshold t, charge 2t for a false positive and 2(1−t) for a false negative. Integrating from zero to one gives the Brier score. Each reported band integrates the candidate-minus-reference difference over that interval on *every* row. The six contributions add up to the loss delta. They are not bins of predicted probabilities. A positive contribution means the reference wins in aggregate over that band. Check the actual operating point separately. See [Dimitriadis et al.](https://arxiv.org/abs/2301.10803).
- **Calendar dependence.** Subtract the overall row mean from each paired loss difference and sum within each date. For a window of width w, use the squared daily sums plus twice the lagged products weighted by 1−lag/w for calendar lags below w. Scale by G/(G−1) and divide by the squared row count, where G is the number of observed dates. A missing date contributes no pair and never turns two dates into neighbors. The 1-, 3- and 7-day windows are sensitivity checks. The command omits a window with fewer than max(8, 2w) observed dates. This reporting rule does not guarantee reliable coverage. Normal intervals can fail with few clusters, long memory, overlapping labels, nonrandom outages or regime changes. See [Newey and West](https://www.nber.org/system/files/working_papers/t0055/t0055.pdf) and [Diebold and Mariano](https://users.ssc.wisc.edu/~behansen/718/DieboldMariano1995.pdf).
- **Selection.** All estimates condition on the supplied candidates. Record competing alternatives and check [selection over shared blocks](../execution/README.md#how-much-did-searching-help) before opening a fresh time window.

## Test a symmetry as a hypothesis

If exchanging two competitors should complement the win probability, evaluate the same fitted predictor on both orderings. If exchanging two sensors should negate the predicted difference, use a signed target. The swapped column is the raw output on transformed input. Check that the transformation is reversible and preserves all required context. Never construct this column from the original output or label.

Convert the swapped forecast back to the original coordinates with `b = 1 − swapped` for binary outcomes or `b = −swapped` for a signed difference. Let `a` be the candidate. The projected prediction `(a+b)/2` reduces loss relative to the **average loss of both views** by exactly `(a−b)²/4` per row. It can still lose against `a` alone. Inspect `projected_vs_original` and keep the original as a control. If the event has a tie outcome, asymmetric rules or different units, justify the transformation first.

## Short-horizon research

Predict the price movement remaining after the assumed arrival delay. Use a second control trained on the full movement from the original decision. Score both against the same delayed target. Keep features frozen at decision time, including in the swapped view. Refit on earlier dates. Evaluate stale observations, missing exits and the first subsequent recorded quote separately. Snapshot updates can lag one leg of a pair.

A correct midpoint forecast alone does not establish a profitable trade. For [binary settlement](../execution/README.md) keep actual cash and unpaired positions. For a short round trip, use the entry ask and exit bid for the chosen side, with size and fees. A displayed price remains a proxy for execution.

## Align a slow and a fast source

Two probability forecasts must refer to the same event, side and horizon. Compare a slow observation with the fast forecast **at the time of that observation**. Evaluate whether this discrepancy still informs the current forecast.

```python
from ml_system.auto.innovation import aligned_innovation

features = aligned_innovation(
    observed=[.7, .4], anchor_then=[.6, .4], anchor_now=[.5, .8],
    observed_ms=[1000, 1000], available_ms=[1300, 2300],
    decision_ms=[1500, 2500], scale_ms=1000,
)
```

The second observation agrees with its contemporary anchor, so a unit update preserves the current 0.8. The first carries a positive surprise measured in log odds. The optional age adjustment multiplies that surprise by `scale_ms / (scale_ms + age_ms)`. A unit update adds the unadjusted surprise to the current log odds. Both are hypotheses. Test against the current anchor, raw probabilities, age alone and their combination. Fit any coefficients using prior data. Check sensitivity to clipping near zero and one.

Supply the latest actual availability of all inputs at `available_ms`. If only event timestamps exist, test explicit delay scenarios and retain the result as an archival diagnostic. A numeric ordering check cannot detect backfilled values.

## Mix two forecasts with delayed feedback

```python
from ml_system.auto.online_mix import replay_mix

r = replay_mix(
    [1, 0, 1, 0], [.2, .2, .2, .2], [.8, .8, .8, .8],
    window_ms=[0, 0, 100, 200], decision_ms=[2, 4, 101, 202],
    end_ms=[20, 25, 115, 215], reported_ms=[30, 180, 125, 225],
    gap_ms=10,
)
assert r.eligible.tolist() == [0, 1, 3]
```

Fit one weight at the start of each time window. A previous row contributes only if both its final report and the end of its evaluation interval plus the gap precede that start. Delayed reports can arrive out of order. Use integer milliseconds on the same clock, one row per decision and forecasts computed before the corresponding outcome. Windows partition decision time. Outcomes can cross boundaries.

For reference `a` and candidate `b`, let `d = b - a`. The squared-loss optimum on eligible rows is `sum(d * (y - a)) / sum(d²)` clipped to [0, 1]. The hard choice uses the candidate only when this unconstrained optimum exceeds one half. Both fall back to the reference when the history is empty or both forecasts agree throughout it. The hard choice also retains the reference on ties.

`weights` and `picks` are per window. `blended` and `selected` match input row order. Compare them with both fixed models and an equal average on the same held-out rows. The fit weights rows equally, so active periods can dominate. Report equal-date sensitivity. Preserve unresolved and abstained rows in a separate coverage account and avoid selecting a policy on the same data used to confirm it.

## Compare delayed quotes on the same decisions

```python
from math import nan
from ml_system.auto.quote_support import quote_support

quotes = quote_support(
    [[.4, .6], [.2, nan]], [[.5, .4], [.6, .5]],
    entry_size=[[5, 6], [4, nan]], exit_size=[[3, 5], [2, 2]], sizes=(1, 10),
)
assert quotes["common"]["rows"] == 1
```

Freeze the intended side and the decision set before joining outcomes. Use rows for intents, columns for lag scenarios and NaN for missing prices or sizes. Supply the first admissible ask at arrival and the subsequent bid at exit for that same contract. Apply the same age, ordering and book validity checks in each column before calling the function.

Compare the observed mean for each scenario with the mean on rows common to all columns. `bounds` preserves each known leg and allows unknown prices anywhere in [0, 1]. This gives bounds on the **mean price difference over all intents** under that price range, before fees. These are identification bounds, not sampling intervals. A common-size subset requires sufficient displayed quantity on both legs in every scenario. Future depth can change which rows survive. Use these subsets to diagnose selection only. Neither display nor record time establishes actual matching, queue priority, impact or fill probability.
