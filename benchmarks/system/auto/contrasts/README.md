# Which ideas survived a change of setting?

The strongest September result was a better probability forecast when the whole market snapshot was available. It failed the follow-up in June. The most useful implementation lesson was how to tell whether a new feature offers new information.

[15 source comparisons](../factor/SOURCES.md) · [Plan](PROTOCOL.md) · [All results](results.json) · [Follow-up design](PEERS.md) · [Every subset](peers.json)

Read a source comparison alongside the local check with `python -m rigorml trading research ubiquant --paired`. Add `--json` for the evidence fields. If the report digests or source index change, the reader withholds the annotation until it is reconciled.

## When more peers seem helpful

At each hourly close, predict which of ten assets will outperform their median from the second following open to the third. Train a standardized logistic regression on 357 hours of each month. Leave three hours before 357 evaluation hours. Repeated predictions for ten symbols at the same hour share an outcome reference. Treat months as the comparison units. The symbols were selected retrospectively. All estimates assume the relevant bars have already arrived.

At first, adding all ten peers beat observing only the first three in all four September panels. They are all from the same exchange. We then used 40 additional [Binance archives](june.json), one for each June and symbol. We also tried every three-name subset, a delayed cross section and a model that ignored peers. Each month has 120 subset scores. The subset comparator averages their losses, with no tuning on the evaluation period.

| Month | Gain against no peers | Gain against average subset | Subsets beating all ten |
| --- | ---: | ---: | ---: |
| June 2023 | −101.09 | −24.22 | 120 |
| June 2024 | −8.98 | −2.07 | 120 |
| June 2025 | +184.83 | +34.88 | 0 |
| June 2026 | +98.67 | +17.43 | 0 |
| September 2023 | +57.35 | +15.13 | 0 |
| September 2024 | −4.78 | −0.56 | 65 |
| September 2025 | +379.63 | +91.49 | 0 |
| September 2026 | +33.69 | +16.68 | 0 |

One unit is 0.000001 Brier reduction. June beat both controls twice. The follow-up required three months and positive mean gains. Do not select a favorable subset or claim a regime change from these eight months. The two sides of the June split coincide with the exchange's [change in timestamp precision](https://github.com/binance/binance-public-data). We verified the hourly grids in the respective units.

**An exact redundancy.** Let m be the equal-weight mean of n values that includes x. Then x minus the mean of the other values equals n/(n−1) times (x−m). With a fixed peer count and fit-standardized contrasts these features are equivalent. All eight months reproduced the same Brier score to numerical precision. Check the algebra before fitting another model. Unequal weights, changing availability or unstandardized regularization require a separate check.

## Evidence by mechanism

The pinned source records cover 44 regions of 40 files. A paper, reported finish and available code describe different things. Source-level comparisons establish at most E1 for a visible rule. First-person profit claims alone stay E0. The retrospective tests below have an E2 ceiling for the local mechanism. None establishes a new costed forward result (E3), independently verified real fills (E4) or audited history (E5).

| Source prompts | Stronger check and failure case |
| --- | --- |
| Jane Street, WunderFund | Check the same forecast with explicit resets. A daily average and a three-scale state each improved one September out of four versus the raw move. Adding a surprise gate improved one of four versus fixed decay. These are deterministic memory tests, with no inference about a tuned GRU or an original contest score. |
| Ubiquant | Compare the full cohort to an incomplete prefix, many alternative prefixes and no peers. The simple September result did not persist consistently. |
| G-Research | Change later rows. Whole-panel scaling changed all 3,570 earlier values per month. Training-only scaling changed none. |
| Two Sigma | Training-only entity means worsened all four months. On the last two assets excluded from fitting, improvements split two and two. |
| Numerai | Remove current-move exposure on each cross section. Mean correlation in September 2023 fell from .06852 to .00004. In 2026 it rose from .02082 to .02798. The control checks dependence on an exposure. |
| WorldQuant, Quantopian | [Recomputed ranking and accounting](../factor/README.md). A constant score allowed column order to replace every selection. The other three rules had positive mean rank correlations and negative simulated net averages at five basis points per side. |
| Optiver | Inserting a redundant update changed 119 of 122 event means and zero duration integrals. Yet the latest snapshot had lower Brier (.19444) than either the event mean (.19740) or duration mean (.20863). This transfers a sampling question to a binary archive. |
| Polymarket | At size 100 the book's marginal level and VWAP differed on 112 of 540 sides. [Depth and queue assumptions](../event_depth/README.md) matter even when the signal is unchanged. |
| Kalshi | On the same public Polymarket feed, remove 1,000 repeated records by identity. Last receipt scored .18208 versus .18612 for midpoint over 262 common observations. This checks a client pattern. Separately the [380 actual venue pairs](../binary/README.md) yielded opposite signs for mixing and no reliable improvement. |

The following constructed cases are arithmetic counterexamples only. They are not empirical returns.

| Source prompt | Simplified rule | Missing condition |
| --- | --- | --- |
| IMC | Each of two positions of eight fits a cap of ten | A joint limit of ten leaves room for only two after the first fill |
| Rotman | A basket gap of one looks favorable | Assumed costs of 1.2 reverse the sign. Missing a leg leaves 50 exposed |
| QuantConnect | Compare a fractional move to a price dispersion times a constant | Rescaling by ten changes the decision. Dividing dispersion by mean price preserves it |
| DeFi prototypes | On volume 1,000 at a fee of 0.6%, gross fees exceed inclusion cost four | At a stale rate of 0.2% they do not. Routed volume, inventory and execution are unknown |

## Reproduce

Use the system dependencies including PyArrow. Keep downloaded files outside the checkout. Follow [source verification](../factor/SOURCES.md#verify-the-cited-spans), [September bars](../factor/README.md), [Marketlens attribution and data](../event_depth/README.md) and [paired archives](../binary/README.md). The last directory below must contain the 456 original responses with matching hashes. A revised public response requires a new snapshot. The June check can be run separately with only September and June bars.

```bash
python -m benchmarks.system.auto.contrasts.study SOURCES SEPTEMBER MARKETLENS PAIR_RAW
python -m benchmarks.system.auto.contrasts.fetch JUNE
python -m benchmarks.system.auto.contrasts.peers JUNE SEPTEMBER
```

Source code from the referenced teams is read as data. These are new mechanism tests using common observations or explicit counterexamples. We did not reproduce the teams' original rankings or place any orders.
