# Which forecasting ideas survive a change of data?

[Independent plan](PLAN.md) · [Decision graph](DESIGN.md) · [First prediction receipt](freeze.json) · [Scoring report](audit.json) · [Transfer plan](FOLLOWUP.md) · [25 prediction receipts](transfer-lock.json) · [Transfer results](transfer.json)

**Our first forecast had 12.9684 sMAPE on M3.** Of 22 complete archive columns, Theta alone had a lower error (12.7620). The choice of method depended on frequency. We used the gap to design a test on **1,784 other series**. Adding one fitted smoother reduced error in two families, left one unchanged and hurt one of the four individual panels.

## What was known when

1. We inspected the [M3 schema and histories](https://pkg.robjhyndman.com/Mcomp/reference/M3.html). We had previously worked with M4 and monthly tourism. We published a [commit with code, plan, graph and forecast digest](https://github.com/moti4k/RigorML/commit/e26726f2603ce6709cca810b6fe99567a3f16933) before opening the participant forecast file or scoring. The learner received exported histories only. The original bundle includes future values. Separation here relies on the importer, process inputs and order of access. Pretraining knowledge is possible.
2. We matched [archived forecasts](https://github.com/cran/Mcomp/blob/28f4e9babfe26607c9274c2c8d0e900a6aa61eec/man/M3Forecast.Rd) by series ID and checked each horizon. The initial evaluator rejected incomplete inputs. We repaired alignment and scalar serialization without changing any forecasts. AAM1 and AAM2 each lack 5,262 required points. Only 2,184 series have complete forecasts for them. On that subset their scores are 13.7647 and 13.9724 versus 12.6387 for our method.
3. After reading the comparison we recorded the transfer plan locally, then froze all 25 outputs before grading them. The transfer source headers and some unlabelled CIF benchmark figures were visible earlier. These are historical simulations. No official standings or agent comparisons follow from them.

## What the archive tells us

We averaged `200 |y − f| / (|y| + |f|)` over each series, then over series. Two zeros contribute zero. There are 37,014 future observations in 3,003 series. The seven overlapping reference values reproduce the rounded results in [Hyndman's recalculation](https://pkg.robjhyndman.com/Mcomp/articles/Comparisons.html). The original publication reports different values for some methods. We use the archived predictions throughout.

| Frequency | First RigorML forecast | Theta |
| --- | ---: | ---: |
| Yearly | **16.2581** | 16.9742 |
| Quarterly | 9.3021 | **8.9563** |
| Monthly | 14.4052 | **13.8920** |
| Other | 4.9115 | **4.4100** |
| All series | 12.9684 | **12.7620** |
| All points, weighted equally | 13.4081 | **13.0512** |

The last observation scored 15.701, seasonal repetition 15.186, the fixed mixture 13.735 and the strongest individual rule in hindsight 13.381. Every group independently selected a learned mixture. Against Theta we won on 1,304 series and lost on 1,699. The paired 95% interval for the reduction is [−0.449, +0.041] points. We resampled series within frequency 4,000 times. Cross-series dependencies can make these intervals too narrow.

### Ten strongest complete columns under this score

The mechanism summaries draw on [Makridakis and Hibon, Table 2](https://doi.org/10.1016/S0169-2070(00)00057-1) and [Hyndman and Billah](https://robjhyndman.com/papers/Theta.pdf). Each last column proposes an experiment. A score difference between entire systems cannot establish the effect of one component.

| Archive | sMAPE | Mechanism | What to isolate |
| --- | ---: | --- | --- |
| THETA | 12.7620 | Separate local level and long trend | Fit gain, remove lag compensation, remove seasonal filter |
| ForecastPro | 13.0560 | Expert choice among statistical models including intermittent demand | Route sparse series separately and compare with pooled selection |
| ForcX | 13.0885 | Inspect outliers and seasonality before choosing a rule | Vary the preprocessing decision with a fixed library |
| COMB S-H-D | 13.1301 | Average level, linear trend and damped trend | Compare learned weights with equal weights on exactly these three |
| RBF | 13.2785 | Rule-based forecasting adjusts level and slope | Use disagreement to shrink only the slope |
| DAMPEN | 13.2837 | Exponential smoothing with decaying trend | Vary trend persistence by horizon |
| PP-Autocast | 13.6003 | Damped extrapolation | Check whether long-horizon gains survive recent breaks |
| B-J auto | 13.7192 | Restricted ARIMA search | Test the increment from residual autocorrelation |
| SMARTFCS | 13.7769 | Choose among smoothers and moving averages | Match the validation budget of one window per series |
| AutoBox2 | 13.8188 | ARIMA family with possible interventions | Compare robust fitting and explicit break indicators |

## Does the additional rule transfer?

The monthly gap motivated a gain fitted on one-step errors, half the regression slope and a correction for smoothing lag. For gain a and history length n the correction in steps is `sum((1−a)^j, j=1..n−1)`. A prefix-only seasonal test controls multiplicative adjustment. The original mixture and controls stay eligible. The intervention changes the choice set and subsequent weight fitting. Each ablation adds exactly one alternative to the same base.

| Future panel | Series | Base | Full | Fixed gain | No seasonal filter | No lag correction | Full gain, paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CIF 2016 | 72 | 11.2349 | 11.2349 | 11.2349 | 11.2349 | 11.2349 | 0 [0, 0] |
| Hospital | 767 | 17.9814 | 17.2628 | 17.7667 | 17.4795 | 17.2342 | +0.719 [0.571, 0.874] |
| Tourism quarterly | 427 | 14.4632 | 14.5003 | 14.5018 | 14.4632 | 14.5025 | −0.037 [−0.153, 0.081] |
| Tourism yearly | 518 | 38.9484 | 38.1736 | 38.9470 | 38.1736 | 38.1796 | +0.775 [0.500, 1.078] |

Tourism counts once. Equal-family gains were **+0.3625** for the registered change, +0.0654 with fixed gain, +0.2965 without seasonal filtering and +0.3707 without delay compensation. CIF kept the fixed average in every arm. Only the fixed-gain variant missed the predeclared transfer rule. The results support testing fitted gain. They give little reason to require delay correction. Three families and one final window each leave substantial uncertainty. On M3 **after** reading the archive the full change scored 12.7050 and the no-delay variant 12.6854. These cannot replace the first result.

## Use on another panel

For unrelated tasks or asynchronous series, define groups whose histories would actually be available at the same decision. Use a separate final window. A file is a JSON list of rows like `{"id":"a","group":"monthly","period":12,"horizon":3,"values":[1,3,5,4,0,2,6,5]}`. Use unique IDs, finite nonnegative observed values and positive integer periods and horizons. The output contains each rule, the selected forecast and the origin checks by group. Replace the sample path below with your history.

```bash
digest=$(python -c 'from pathlib import Path; from ml_system.auto.seal import sha; print(sha(Path("history.json")))')
python -m rigorml auto panel-forecast history.json base.json --expect "$digest"
python -m rigorml auto panel-trial history.json extra.json --expect "$digest" --arm lag
```

Keep the base command for rollback. To investigate a mechanism outside the library, call `ml_system.auto.panel_forecast.solve(rows, additional={"custom": predict})`. Your function receives the available prefix, period and requested horizon. Return one finite nonnegative value per step. Avoid using later validation rows in any transformation.

## Reproduce the archive run

Use a clean checkout, new output paths and a separate environment. We used Python 3.12.7, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.7.2, pandas 2.3.3, xarray 2025.1.2 and rdata 1.0.0. Only the archive reader requires rdata. Review [source permissions and pinned hashes](sources.json) before fetching. For research with real access boundaries keep the raw files in a separate evaluator account.

```bash
python -m pip install -r ml_system/requirements.txt rdata==1.0.0 xarray==2025.1.2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module=benchmarks.system.auto.blind_series
digest=$(python -m "$module.data" m3 raw history.json --fetch)
python -m rigorml auto panel-forecast history.json prediction.json --expect "$digest"
python -m "$module.audit" raw prediction.json --fetch > first-report.json
receipt=$(python -m "$module.follow" raw followup --fetch)
python -m "$module.follow" raw followup --audit "$receipt" > transfer-report.json
```

One thread, 2.66 CPU seconds for the first solver, 34.18 CPU seconds for the 25-run batch and 5.77 CPU seconds to score it. Arms have the same access to data and origins. Costs vary by arm. The local repeat reproduced the first report and all 25 prediction files byte for byte. Timings and the digest covering them vary. The first audit requires exact prediction bytes. If your numerical stack differs, record that mismatch and run a separate replication instead of replacing the original receipt.

We used [Mcomp](https://pkg.robjhyndman.com/Mcomp/) and the [Monash archive](https://forecastingdata.org/) by Godahewa, Bergmeir, Webb, Hyndman and Montero-Manso. The [CIF](https://doi.org/10.5281/zenodo.4656042), [hospital](https://doi.org/10.5281/zenodo.4656014), [quarterly](https://doi.org/10.5281/zenodo.4656093) and [yearly](https://doi.org/10.5281/zenodo.4656103) panels use CC BY 4.0. Only derived summaries and digests are included.
