# When should we switch models?

[Follow-up](FOLLOWUP.md) · What changes when training observations arrive late, and when should we keep a slow starter?

Start with a fixed winner and compare two ways to revisit it as labels arrive. Across four previously inspected development tasks the rolling window beat the fixed winner on three and lost on appliance energy. A separate change to the blending formula failed its prespecified test on all three time series. The default stays unchanged.

[Run the replay](#replay-a-decision) · [Check a competing explanation](#which-part-of-the-blend-helped) · [Rebuild the study](#rebuild-from-existing-data)

## Replay a decision

Run from the checkout. The command reads the included Seoul block scores locally. It makes zero agent calls.

```sh
python -m rigorml auto team examples/auto/team.json \
  --study benchmarks/system/auto/decisions/long560.json \
  --panel ridge linear_mean hist hist_season \
  --pilot-blocks 8 16 32 --feedback-lags 0 1 4 --evidence-only
```

Read `development.feedback.scenarios`. All rules predict block 9 first. The fixed rule keeps the best method from the resolved pilot. The expanding rule picks again using all available scores. The rolling rule uses up to the latest eight resolved blocks. Ties follow the declared panel order. At four extra blocks of lag only the first four pilot blocks are initially visible. Each policy must work with that same information.

**Check whether the control changed.** `development.lag_comparison` also compares every policy with the same model, chosen using the pilot prefix available under the longest lag. On appliances the rolling rule lost by 10.04 RMSE at zero extra delay and won by 12.08 at four blocks against the respective pilot winners. The winner itself changed from the equal blend to the tree. Against that same tree the rolling rule won at all three delays. Both comparisons matter. A sign reversal triggers a review signal and never changes the selected method by itself.

For a new project supply its own [boost study](../BOOST.md), method names and matching task card. Verify the true order, coverage, label clock and what predictors could have known at forecast time. Additional lag only withholds scores from the selector. If training labels also arrive later, refit the underlying panel with that delay. The archived reports contain retrospective diagnostics including the best single method in hindsight. Keep this material outside any blind assessment.

The [rolling-origin procedure](https://otexts.com/fpp3/tscv.html) motivates the chronological evaluation. [Temporal distribution shift](https://arxiv.org/abs/2402.08672) motivates comparing different amounts of history. [Online learning with delayed feedback](https://proceedings.mlr.press/v28/joulani13.html) motivates making the feedback clock explicit. The rules and results below are local experiments.

## What changed after eight blocks?

The table uses zero extra delay. All columns use the same later observations. Lower is better. RMSE pools squared errors across observed rows before the square root. Log loss uses a row-weighted mean. Each archive contains the panel, data digest, package versions, scores and paths to the derived comparisons.

| Development data | Evaluation rows | Fixed | Expanding | Rolling |
| --- | ---: | ---: | ---: | ---: |
| [Bike sharing](long275.json) · RMSE | 1,340 | 84.53156 | 85.22516 | **83.34067** |
| [Appliances](long374.json) · RMSE | 1,344 | **404.04541** | 409.20704 | 414.08783 |
| [Seoul bikes](long560.json) · RMSE | 1,344 | 433.36494 | 425.82205 | **416.53429** |
| [Bank marketing](frequent.json) · log loss | 11,301 | 0.57075 | **0.56383** | 0.56558 |

The first three studies use 64 daily forecast origins each and score the last 56 days. The fourth reuses 16 bank blocks in file order and scores the last eight. File order is a development assumption. The bank data lack an audited deployment timestamp.

**Inspect the pilot before acting.** For Bike Sharing, day two supplied 11 of 156 usable hours but 72.82% of the pilot winner's squared error. Removing two neighboring blocks changed the winner in two of seven possible deletions. The counts for appliances, Seoul and bank were 2, 0 and 2 out of 7. Seoul's pilot was stable under that test, yet a fixed equal blend scored 397.698, better than all three policies. Stability alone cannot certify the choice.

## Which part of the blend helped?

Use Ridge as A and the histogram tree as B. Within each completed day set `g = B − A`, `D = sum(g²)` and `w = sum(g × (y − A)) / D` on the same observed rows. Dividing both sums by coverage gives the same daily weight. The pooled control uses sums to preserve the original row weighting on days with missing targets.

- `half` always gives B weight 0.5.
- `pooled` averages weights with mass D and clips the final weight to [0, 1]. A neutral pseudo-day has the mean mass across eligible days, including zeros.
- `pooled_clip` clips each daily weight first and retains the same masses.
- `equal` and `equal_clip` give each positive-mass day one vote plus one neutral vote. The former clips after averaging, the latter before averaging. With no disagreement all four fitted rules return 0.5.

| RMSE at zero extra lag | Half | Pooled | Pooled clip | Equal | Equal clip, proposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bike sharing | 84.808 | 84.233 | **84.006** | 84.831 | 84.275 |
| Appliances | **404.045** | 407.352 | 405.269 | 409.924 | 405.896 |
| Seoul bikes | **397.698** | 406.017 | 401.991 | 401.349 | 399.209 |

**Decision.** Advance `equal_clip` only if it beats both controls on at least two series and loses less than 1% on the other at zero lag. It lost to the stronger control by 0.049%, 0.458% and 0.380% respectively. Selecting on the other two tasks after this result gave one tie and two losses against `half`. The script also excludes both bike tasks together when evaluating a bike task.

**A narrower lead.** Clipping each daily weight before pooling improved on `pooled` at both 0 and 4 extra blocks of lag for each series. It beat `half` only on Bike Sharing. At zero lag, deleting each possible contiguous week from evaluation left it ahead of `half` in 50, 5 and 1 of 50 deletions respectively. Deletions overlap and leave earlier training and decision histories unchanged. These are sensitivity checks. They do not supply independent trials or confidence bounds.

The evidence graph stores 48 paired contrasts across six comparison groups. Related wins and losses travel together in a separate search channel. Shared fits and delays do not create extra votes in the idea queue. Inspect a comparison with `python -m rigorml auto graph --sources --id observed:blend-long560-pooled-pooled_clip-0`.

## Rebuild from existing data

```sh
python -m benchmarks.system.auto.decisions.study
python -m benchmarks.system.auto.decisions.stability
```

The first command verifies the saved summaries and computes the adoption decision and transfer checks. The second reports the two chronological halves and every seven-day exclusion. For fresh fits follow the [UCI input instructions](../BOOST.md#reproduce-these-development-results). Use a new output directory. Bank requires the optional CatBoost and LightGBM packages.

```sh
python -m examples.research.boost_development /path/to/uci /tmp/reports long275 long374 long560 --blend-delays 0 4
python -m examples.research.boost_development /path/to/uci /tmp/reports frequent
python -m benchmarks.system.auto.decisions.study --reports /tmp/reports --output /tmp/new-archive
```

The 192 refitted origins matched all ten existing control scores per origin. The rebuild checks the original historical blend against the new pooled formula. The bank report in this study came from the [previous experiment](../BOOST.md).

## Operational checks

`python -m benchmarks.system.auto.reasoning.allocation` replays prior measured costs at 2, 4, 6 and 10 seconds. Only at 6 seconds did ranking by expected gain per second choose a different pair. Its sum of follow-up gains was 47.56 versus 50.86 for both the portfolio and highest-gain rules. That sum measures the value assigned to separate experiments. It cannot predict their joint ensemble score.

`python -m benchmarks.system.auto.decisions.recovery` runs a local POSIX process-loss drill on simulated 7- and 30-day clocks. See [checkpoints](../../../../CHECKPOINTS.md) for what still needs testing on a live host.
