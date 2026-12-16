# Can short history decide which forecast to train?

Freeze before running the four archives. One retrospective panel. Some series have informed other work in this repository. None is a sealed competition test.

| File | Recorded input | Forecast | Day in ticks |
|---|---|---|---:|
| ETTh1.csv | HUFL | OT | 24 |
| ETTh2.csv | HUFL | OT | 24 |
| SeoulBikeData.csv | Temperature | Rented Bike Count | 24 |
| energydata_complete.csv | T1 | Appliances | 144 |

All use six steps ahead. Assume both completed observations are immediately available at each origin. Keep closed rental hours, spikes and all archive rows. No interpolation. Same one-thread allowance of two seconds per fixed Ridge including feature construction. Record actual times and any overrun. No tuning. A late finish disqualifies a comparison from an equal-budget claim.

Use the first quarter for descriptive discovery. Freeze frequency and slice thresholds there. A second-quarter check orders six changes per history length. Keep two from each ranking plus the control for a simulated decision. Actually run everything twice more with expanding fits at the half and three-quarter boundaries. Exclude every training target at or after each boundary. Score identical origins for all arms, dropping targets outside their evaluation quarter. Pool later squared errors by row within a series to identify which long-context winner a shortlist would miss. Record each individual winner, including a retained control. Aggregate by series, noting the shared source of the two transformer series.

Compare a recent autoregression with daily harmonics to the same regression with daily and weekly memory. Test lagged values, trailing Haar details, a fixed-gain level and slope filter, nonlinear deviations, harmonic projections and volatility interactions one at a time against the corresponding control. Never feed in timestamp identifiers. Include an additional check that shuffles contiguous blocks of extra training features exclusively. Slice by the initial medians of one-day volatility and source band amplitude. Slices and winner rankings are descriptive.

Primary metric is RMSE. Test paired squared-error reductions in each late period via 8,191 common sign draws over full blocks of one and two days or four and eight horizons, whichever is longer. Require 12 blocks at each scale. Incomplete tails still enter RMSE. Use the maximum p over both periods and scales, and Holm at 5% over all 52 contrasts, counting missing tests. Require positive gain in both periods and improvement over the shuffled counterpart in both for augmented arms. The block null assumes independent symmetric sums. Trends and persistent dependence can invalidate it. Other diagnostic families have separate exploratory adjustments. No claim about causation.

## Independent synthetic controls

Seeds 1500–1519, 8,192 ticks, period 24, horizon six. Record all 20 results per process. Expect no reliable discovery from independent noise or independent autoregressions. Check forward and reverse orientation, nonlinear amplitude with zero expected linear covariance, a change in direction inside the diagnostic prefix, and a quarter-cycle phase reversal. Separately inspect the optional I(1) test using shared and independent random walks and a broken slope. Count the number of detections. No thresholds selected from results. Positive simulations are implementation checks. A small negative panel cannot certify a false-positive rate.
