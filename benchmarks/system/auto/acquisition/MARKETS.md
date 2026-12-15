# Does the tape help, or is it just fresher?

Fixed before computing the forecasts. Use [Marketlens, Polymarket BTC five-minute markets, 15 June 2026 UTC](https://doi.org/10.5281/zenodo.21933084), CC BY 4.0. The archive description discloses the daily class total. This is a retrospective probability diagnostic. Keep all 288 contracts, one decision each, 150 seconds after opening. Evaluate first and last 144 separately. Only Up probability, no positions or fills.

At each decision budget two seconds for processing. Use the last received full snapshot no older than 65 seconds at the input cutoff. Fallback to 0.5 for missing or crossed quotes. No deltas. Interpreting prices as Up probabilities follows the deposit's YES-centric convention.

1. Control is the snapshot midpoint. Compare a static top-of-book size adjustment as a diagnostic, weighting each quote by the opposite size.
2. Primary addition is the volume-weighted transaction price in the last ten seconds of the cutoff. Require both exchange and collection time at or before cutoff, positive size and a valid price. Blend it equally with the midpoint. With no valid trades or quote, retain the control.
3. For the timing control, end the same transaction window at the snapshot's collection time. Also stress both sources by 30 additional seconds. Report coverage and the unblended trade estimator with the same fallback.

Measure Brier score per contract. Within each half use 5,000 circular replicates of twelve-contract blocks, seed 2701. Adjust the primary intervals for the two halves. Support a gain for this day only if the primary lower bound is positive in both. Interpret losses at matched freshness as a reason to compare higher-frequency quotes first. Market selection, fees, execution, the unseen local receiver and across-day variance remain untested. Adjacent clock blocks within one day cannot establish economic value.
