# When does a seasonal miss predict another one?

**A promising interaction failed to transfer.** On British cash withdrawals it reduced squared error against the same additive predictors in 100 of 108 series. On tourism it increased error in 224 of 366. A follow-up on three other datasets tested whether to reduce the size of the correction. Neither rule cleared its replication threshold. Keep both optional.

[Try it on your forecasts](../../../../DISCOVERY.md#follow-a-hypothesis-into-the-next-window) · [First design](PROTOCOL.md) · [Second design](REVISION.md) · [Implementation](../../../../ml_system/auto/interactions.py) · [Tests](../../tests/test_interactions.py)

## What was the hypothesis?

The source task is one-step daily ATM withdrawals. A seasonal forecaster borrows last week's level. Would the signed error from a week ago be more useful when today's forecasts disagree in a pattern we have not seen recently? One possible objection is that the seasonal error and unusualness independently predict mistakes. We fitted those two main effects and kept their coefficients fixed when adding one interaction.

We searched six signed corrections and five conditions using the middle fifth of the source series. [All 30 comparisons](choice.json) are retained. The selected pair was seasonal error and distance to the nearest recent forecast pattern. No other dataset influenced that selection. We carried the operator to monthly series with a 12-step cycle and to a daily birth series with a seven-step cycle. Each series got its own fit from its first 60%. The final fifth supplied errors, one row at a time.

### From analogies to operations

Let f be the current vector of expert forecasts, z its deviation from the expert mean and p the known period. The error history contains target minus each forecast on the previous p ticks. Missing feedback contributes zero to memory, and observed ticks alone contribute to averages. Each operation maps to one value per decision. These mathematical analogies do not assert that a forecasting process follows a physical or biological law.

| Origin | Quantity computed by the [code](../../../../ml_system/auto/interactions.py) | Failure to look for |
|---|---|---|
| Feedback control | Last signed mean error | Negative serial dependence |
| Multiple memory scales | Last error minus average error over p ticks | Noise mistaken for change |
| Periodic filtering | Signed mean error p ticks ago | Phase or schedule moves |
| Evolutionary selection | Average z using exponential weights on negative normalized past MSE | Selection follows a transient |
| Game theory | Weight z by exponential penalties on worst per-tick squared loss relative to the best expert | A single outlier dominates |
| Graph diffusion | Average fitness across experts using a Gaussian kernel on error trajectories, normalize, combine z | Clones crowd out an independent expert |
| Symmetry | RMS of z, invariant to a common offset and reflection | Small disagreement hides a shared bias |
| Thermodynamics | Normalized Shannon entropy of the exponential weights | Equal skill and equal ignorance look alike |
| Immune recognition | Minimum RMS distance from z to the previous p centered vectors | Changes in scale inflate distances |
| Ecological diversity | One minus the sum of squared shares of winning ticks, splitting ties | Alternating noise looks like specialization |
| Common factors | Energy of the mean residual divided by mean energy of expert residuals | A common shift is already priced into the latest forecasts |

For each pair we fit a ridge model of the error of the unweighted average. Include an intercept, centered forecasts and the two signals. Standardize nonconstant columns within fit and clip at five standard deviations. Multiply the two standardized signals and subtract their least-squares projection onto the additive design. Scale the remainder by its fit RMS and clip again. Projection removes linear redundancy on fit before clipping. Fit one regularized coefficient on the additive residual. Zero residual variation yields a zero step. Controls include either ingredient alone and the reversed step. An agent can supply a new direction or state independently of the table.

## First test

**How to read the tables.** Each entry is 100 times the median across series of (comparator MSE − candidate MSE) divided by the equal-forecast mean's **fit** MSE. The unit is a point on that reference scale. It is not a percent reduction in the comparator's test error. Positive values favor the candidate. Simple picks the best individual, arithmetic mean or linear stack on the middle fifth. The primary comparison is against Additive. [All MSEs, counts and diagnostics](results.json) · [Archive credits](sources.json)

| Family | Series | Scored ticks | Better / worse vs additive | Additive | Seasonal only¹ | Distance only¹ | Reversed | Simple |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NN5, source | 108 | 16,702 | 100 / 8 | +6.263 | +6.832 | +5.992 | +21.480 | +7.308 |
| Tourism | 366 | 20,221 | 142 / 224 | −0.940 | −2.716 | −1.454 | +0.036 | −1.851 |
| FRED-MD | 107 | 15,087 | 45 / 62 | −0.028 | −0.079 | −0.024 | −0.001 | −0.222 |
| US births | 1 | 1,459 | 1 / 0 | +3.745 | +3.812 | +3.631 | +20.893 | +3.700 |

¹ These variants retain the same underlying linear stack. NN5 had three duplicate trajectories and 146 unscored final ticks. We used the [version with gaps](https://zenodo.org/records/4656110). The [filled archive](https://zenodo.org/records/4656117) uses the full series for imputation.

FRED-MD illustrates why we locked the median. The mean advantage against additive was +23.754 points despite 62 losses. Its archive contains transformed economic indicators. We cannot infer availability on a historical release clock. A single time series also cannot show transfer across many populations.

### Which decisions failed?

For additive error e and proposed change h, the exact improvement in squared error is h(2e − h). A step can point in the wrong direction or overshoot the target. For a registered large change, |h| exceeds its fit upper quartile. Of 11,855 such changes on tourism, 5,784 went the wrong way, 312 overshot and 5,759 helped. The average normalized gain was −0.05182 for large changes and +0.00264 for the rest. On NN5 the corresponding large-change gain was +0.21507. This motivated a separate test of attenuation.

## Second test

Fit one multiplier between zero and one on the middle fifth. Then estimate separate multipliers for large and other steps, shrinking each toward the global multiplier by one period of average correction energy. Keep the forecast and additive coefficients fixed. [Second protocol](REVISION.md) · [All series](second.json) · [Sources](transfer.json) · [Calibration code](../../../../ml_system/auto/adjustment.py)

| Family | Series | Scored ticks | Wins / ties / losses vs global | Global | Half | Additive | Original step | Simple |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 monthly | 319 | 5,723 | 92 / 131 / 96 | 0 | −0.0152 | 0 | +0.0351 | −3.1061 |
| M4 hourly | 414 | 70,700 | 155 / 171 / 88 | 0 | +0.0006 | +0.0005 | 0 | +0.5027 |
| Victoria electricity | 1 | 3,485 | 1 / 0 / 0 | +0.0012 | +0.0178 | +0.0773 | +0.0012 | +0.4056 |

M1 lost one duplicate and 297 short series. No exact cross-family full trajectory matched. Related domains or overlapping subseries may remain. The ties matter. On M4 the regional rule beat Simple on 326 series but the median comparison against a single multiplier was zero. That does not justify the extra parameters. For a fresh task, first test whether the additive seasonal signal survives realistic feedback delays. Keep the simpler solution available.

## Prior work and scope

[Forecast with forecasts](https://www.sciencedirect.com/science/article/pii/S0377221721008730) uses diversity among forecasts to guide their combination. [Local dynamical analogs](https://doi.org/10.1029/2020GL088986) use related historical states to correct model error. [Error feedback calibration](https://arxiv.org/abs/2610.22872) also uses revealed errors and temporal validation. Our small test uses a nearest distance as a scalar condition on one lagged error. It does not retrieve a neighbor's actual target, fit a multi-horizon correction or compare those papers' full algorithms. No scientific priority claim.

This replay assumes the previous target arrives before the next prediction. It uses public historical observations and hand-built forecasts. It cannot establish leaderboard placement, real-time feasibility or an advantage of one agent over another.

## Reproduce

From the repository root install the [core requirements](../../../../ml_system/requirements.txt). Download the seven zip files listed in [sources.json](sources.json) and [transfer.json](transfer.json) to a fresh folder. All seven are attributed to the respective creators in the manifests under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The scripts derive lag forecasts, coefficients and aggregate errors. They save no raw data to the repository.

```bash
folder=$(mktemp -d)
python -m benchmarks.system.auto.interactions.fetch "$folder"
receipt=$(python -m benchmarks.system.auto.interactions.study "$folder" "$folder/choice.json")
python -m benchmarks.system.auto.interactions.study "$folder" "$folder/choice.json" --expect "$receipt" --out "$folder/first.json"
python -m benchmarks.system.auto.interactions.revision "$folder" "$folder/second.json"
python -m benchmarks.system.auto.interactions.compare "$folder/choice.json" "$folder/first.json" "$folder/second.json"
python -m unittest benchmarks.system.tests.test_interactions
```

Only the fetch step needs the network. The original CPU times were 1.26 seconds for discovery, 0.96 seconds in the four per-family scoring loops combined and 2.32 seconds for the revision. Times exclude dependency installation, downloads, startup, output and independent verification. Repeating the three runs on the same host reproduced all numerical results except timings and timing-dependent receipt hashes. Use a fresh folder on every run. Platform and library differences can affect rounding near ties.


A [second host](replay.log) ran Python 3.14.3 on Linux with NumPy 2.5.5 and threadpoolctl 3.8.0. Across 11,388 per-series MSE entries the maximum absolute difference divided by max(absolute reference, 1e−14) was below 8e−14. The selected pair, series membership, win counts and error categories agreed. The [comparison command](compare.py) rejects differences at or above 1e−6 on that scale. This is a numerical replay with the same algorithm and inputs.
