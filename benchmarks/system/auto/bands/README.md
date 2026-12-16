# A nearly calibrated forecast can miss the busiest hours

For Seoul in September–November, the 28-day rolling interval covered **89.97%** of all observed counts, yet only **77.50%** when the previous week's count was high. The fixed interval covered **75.60%** overall and **65.00%** at peaks. Refreshing increased mean width from 1,306 to 2,450 rentals. A team planning capacity should inspect the hours when errors are most costly.

[Study protocol and datasets](PROTOCOL.md) · [Results and sample counts](results.json) · [Follow-up design](FOLLOWUP.md) · [User guide](../../../../SCIENCE.md#how-often-does-an-interval-miss-the-busiest-periods)

## Four tests using the same point forecasts

Each row checks 91 days. Both methods have a 90% target. The peak slice uses a forecast above the initial 90th percentile. The score charges interval width plus 20 times the distance outside the interval. Reported gain equals fixed score minus rolling score, in local rental units. The final column shows circular block bootstrap percentiles with nominal 98.75% mass per comparison. Each row has only 13 weeks.

| Origin | Observed hours | Peak hours | All coverage, fixed → rolling | Peak coverage, fixed → rolling | Gain | Percentiles |
|---|---:|---:|---:|---:|---:|---:|
| DC, June 2012 | 2,184 | 229 | 91.85 → 90.52% | 85.15 → 82.53% | −4.2 | −15.8 to 6.7 |
| DC, Sep 2012 | 2,109 | 226 | 84.21 → 88.57% | 73.45 → 78.76% | 19.3 | −12.6 to 61.7 |
| Seoul, June 2018 | 2,184 | 400 | 94.64 → 88.19% | 86.50 → 78.75% | 60.7 | −487.9 to 599.7 |
| Seoul, Sep 2018 | 2,184 | 160 | 75.60 → 89.97% | 65.00 → 77.50% | 708.0 | −167.3 to 1,670.1 |

No panel passed the combined score and coverage rule. Waiting an extra day for reported counts cut the June Seoul gain from 60.7 to 7.3. DC lacked three calibration pairs in June and 75 evaluation pairs in September. All Seoul pairs were observed. Missing hours can change which cases are evaluated.

In Seoul's September panel the fraction of errors exceeding the calibration threshold rose from 10.0% to 24.5% overall and from 20.0% to 35.6% at predicted peaks. Residual variance within the two forecast groups grew from 206,906 to 438,851 squared rentals. Variance between their means rose from 21,378 to 33,930. This points to variation within regimes as a priority for diagnosis. Group membership explains little of the total variance.

## Which change matters?

The primary comparison changes both refresh frequency and history length. After inspecting it, we kept the same 56-day history and tried daily refresh, then separate quantiles for peaks and ordinary hours. No slice needed the pooled fallback. A positive final column favors conditioning over pooled refresh.

| Origin | Fixed minus refreshed score | Peak coverage, pooled → separate | Mean peak width, pooled → separate | Gain from conditioning |
|---|---:|---:|---:|---:|
| DC, June | 3.1 | 84.72 → 92.14% | 306 → 478 | −4.6 |
| DC, Sep | 20.8 | 76.11 → 84.51% | 297 → 397 | 5.1 |
| Seoul, June | 150.6 | 85.00 → 89.50% | 2,172 → 3,391 | 103.4 |
| Seoul, Sep | 484.2 | 70.00 → 86.88% | 2,092 → 4,018 | 133.6 |

Separate widths increased peak coverage on all four panels at the cost of much wider intervals at peaks. All four ranges for the additional score gain include zero. DC in June got worse overall. Keep this option experimental. The origins reuse earlier data, and the same two cities were used in previous investigations. These results do not establish transfer to new populations.

## Reproduce

Using the system benchmark dependencies, download the two UCI archives linked in the protocol. The runner checks both file hashes before reading counts. Choose a new output file.

```bash
python -m benchmarks.system.auto.bands.replay washington.zip seoul.zip check.json
python -m unittest benchmarks.system.tests.test_bands
```

[Angelopoulos and Bates](https://arxiv.org/abs/2107.07511) describe the calibration rank. [Barber et al.](https://arxiv.org/abs/2202.13415) study departures from exchangeability. [Gibbs and Candès](https://arxiv.org/abs/2106.00170) provide a different adaptive procedure. The rolling rule here uses a fixed probability level and recent residuals. It has no claimed coverage guarantee under drift.
