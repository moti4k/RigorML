# Does an earlier message on one venue help on another?

**Keep the single-venue controls.** In eight held panels, adding the other exchange helped predict activity in five, price response in six and a displayed-volume threshold in one. The price rule acted only seven times. Neither costs nor stability supported an execution claim.

[Use your own events](#try-your-own-feeds) · [Инструкция на русском](README.ru.md) · [Protocol](PROTOCOL.md) · [Implementation decisions](DETAILS.md) · [Training receipt](lock.json) · [Held results](scored.json)

## Three different predictions

We used BTCUSDT and ETHUSDT linear perpetuals on Binance USD-M futures and Bybit. Each target exchange gets one model per instrument. Train on September 1 and October 1, 2026 UTC. Test November 1 and December 1 separately, with coefficients locked. The primary panel contains 42,050,061 trades and 26,510,075 best-quote rows including fit. An observed row needs both the exchange and collector timestamps strictly before the decision. For six out-of-order held quotes, a later arrival could carry an older exchange state. Our reader keeps the latest visible state. In 17,830 grid checks a fresh exchange-only quote would have included data still in transit. That count uses the full eight daily grids before trimming and sampling.

| Held quantity | Recipient feed | Add other venue | Other venue 500 ms older | Other venue shuffled |
|---|---:|---:|---:|---:|
| Activity log score per 100 ms ↑ | −2.570968 | −2.559121 | −2.631420 | −2.659320 |
| Two-second price MSE in bp² ↓ | 1.273466 | 1.272037 | 1.276943 | 1.283986 |
| Clearance Brier loss, 250 ms ↓ | 0.016943 | 0.016972 | 0.016991 | 0.017008 |
| Clearance Brier loss, 750 ms ↓ | 0.012589 | 0.012680 | 0.012657 | 0.012601 |

Each cell averages eight panel means. Raw observations share market shocks and two calendar days. Neither individual bins nor instruments are independent replications. The shuffled input rotates five-minute blocks inside each hour. It sometimes uses future data and serves only as a negative control. The older and shuffled cases keep cross-model coefficients fixed. A temporal mismatch can hurt even when local data alone suffice.

* **Activity.** On 6,902,400 bins a [discrete Hawkes model](../../../../ml_system/auto/excitation.py) predicts the number of distinct message availability times. Nonnegative exponential kernels decay over 200 ms and 5 s, using previous bins only. A row sum below one bounds the branching matrix spectral radius. A zero bin could be feed silence. The held variance-to-mean ratio ranged from about 8 to 64. Use the conditional Poisson score for comparison. A full conditional distribution needs further checks.
* **Price.** The ridge model sees book imbalance, depth, spread, update age, order flow, trailing returns, trade pressure and activity states. There were 97,364 eligible paired decisions on the five-second grid and 88,036 with measurable responses at both delays and enough size on both displayed sides. The held online variant updates once per hour using only matured outcomes, resets daily and retains training scaling. Mean MSE fell to 1.271975 locally and 1.270195 with the other feed. This comparison shares the same test data as the fixed model.
* **Economics.** The frozen two-feed rule crossed only when the absolute forecast exceeded 1 bp. All seven eligible actions were in December. Mean modeled outcome per such action at 250 ms was −2.31 bp after crossing the displayed spread twice and subtracting an assumed 0.5 bp per side. At 750 ms it was −1.29 bp. With abstentions and equal panel weights the first figure becomes −0.000129 bp per evaluable decision. The hourly update did not trade at this threshold. Seven scenarios are too few to estimate deployable performance. We have no knowledge of the user's commissions, actual latency or fills.

## Passive orders and adverse selection

Both sides were assessed at every common decision, separately from the price signal. At arrival the quoted price must still be the same-side best. Starting strictly after a 100 ms guard, count only opposing trades at that exact price. A touch change wins a timestamp tie with volume. End at one second, or censor when the recorded path breaks.

| Assumed delay | Attempts | Resolved | Enough for 0.001 | Enough for 0.001 plus visible queue | With later mark | Mean signed move after clearance | Other resolved moves |
|---|---:|---:|---:|---:|---:|---:|---:|
| 250 ms | 194,728 | 188,814 | 86,322 | 3,779 | 3,686 | −0.915 bp | +0.019 bp |
| 750 ms | 194,728 | 187,856 | 68,988 | 2,655 | 2,595 | −0.841 bp | +0.013 bp |

The five-second move starts from the arrival midpoint and is signed for the passive side. The adverse association is conditional on the volume test and observable marks. It is not a return from the order price. The snapshots cannot reveal priority, iceberg size, the user's cancellations, partial executions or whether a hypothetical order would have changed the path.

At 250 ms, 4,496 arrivals lacked a usable observation and 1,418 more ended early. The [competing-risk estimator](../../../../ml_system/auto/venue.py) removes unknown arrivals and tracks volume clearance, touch loss and censoring separately. At one second, averaging panel estimates for bids gives 1.79% clearance and 33.12% touch loss. On asks the estimates are 1.71% and 33.23%. Censoring can depend on activity. The Brier comparison uses observed outcomes only. A [separate raw-window scan](independent.py) matched outcome codes across [552,192 grid-side-delay cases](independent.json) before the common feature filter and matched elapsed times wherever the arrival was observable.

## Two attempts to explain the reversal

**Grouping and time.** We saw the improvement for Bybit targets reverse between November and December. The provider [documents a Bybit infrastructure change](https://docs.tardis.dev/historical-data-details/bybit) on November 12. Median Bybit quote collector minus exchange time fell from 36.8 to 4.0 ms on BTC and from 35.6 to 6.2 ms on ETH. These differences include clock offsets. The [clock protocol](CLOCKS.md) compares four group definitions. SOL was added after the initial result. The reversal persisted on all three assets across all four definitions. See [both venue directions](clocks.json). Changing the grouping changes the target as well. Two dates cannot isolate a cause.

**Level versus timing.** We then added XRP, checked [an exact decomposition](RATES.md) and tested a causal correction using only the preceding hour. A positive entry means higher conditional log score for forecasting Bybit arrivals using both venues. Units are nats per 100 ms bin.

| Asset | November gain | December gain | December total-rate term | December within-hour timing term | December after updating both models |
|---|---:|---:|---:|---:|---:|
| BTC | +0.077606 | −0.046561 | −0.006739 | −0.039822 | −0.040866 |
| ETH | +0.074697 | −0.025253 | −0.011537 | −0.013716 | −0.014752 |
| SOL | +0.022003 | −0.000045 | +0.000299 | −0.000344 | −0.000010 |
| XRP | +0.023145 | +0.000229 | +0.002425 | −0.002196 | −0.001140 |

On XRP the aggregate sign did **not** reverse. The better hourly total masked worse timing. In the reverse direction, forecasting Binance activity, the within-hour term was positive on all eight asset-days. This post-hoc pattern needs new dates. The exact decomposition uses totals from the entire hour and cannot be fed to a predictor. Only the last column uses strictly previous hours. It failed the registered rescue condition. [Detailed rates and weights](rates.json)

## Try your own feeds

From a RigorML checkout with [core dependencies](../../../../ml_system/requirements.txt), supply one CSV per venue per complete UTC day with integer microsecond columns `timestamp` (exchange) and `local_timestamp` (receipt). File order determines the target labels first and second. Use the same instrument and message unit throughout. Inspect source outages, timestamp precision, data permissions and capture location first. Each day needs activity in the first and last minute. This command uses only timestamps.

```bash
python -m rigorml auto intensity \
  --fit 2026-09-01 first-sep.csv.gz second-sep.csv.gz \
  --fit 2026-10-01 first-oct.csv.gz second-oct.csv.gz \
  --test 2026-11-01 first-nov.csv.gz second-nov.csv.gz \
  --output comparison.json
```

Inspect `results.first.arrival.tests[0].difference`. Positive values mean the other stream improved the forecast of the first stream's activity. Compare the reverse direction. The visible variant counts exchange-time groups at first receipt, floor delays those groups to at least 50 ms after exchange time and event ignores receipt. Event is unavailable in real time. Output is local and exclusive. The tool does not contact an exchange, infer arbitrage or send orders.

## Registration trail

The main design, implementation details and rate follow-up have local pre-run digests. The clock follow-up was written before fetching SOL, but its local pre-run digest was overwritten by a result receipt. The published result binds the evaluated code and clock design together. There is no independent timestamped registration for this developer replay.

## Reproduce the study

Source data come from [Tardis public first-day samples](https://docs.tardis.dev/downloadable-csv-files/overview). Check [field definitions](https://docs.tardis.dev/downloadable-csv-files/data-types), [Binance](https://docs.tardis.dev/historical-data-details/binance-futures) and [Bybit](https://docs.tardis.dev/historical-data-details/bybit) before reuse. Only file hashes, fitted statistics and summaries are distributed. Download needs roughly 1.1 GiB and additional cache space. If an archive changes, record a separate version. Keep raw observations private.

```bash
python -m benchmarks.system.auto.venues.verify
python -m unittest benchmarks.system.tests.test_venues
work=$(mktemp -d)
M=benchmarks.system.auto.venues
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m "$M.fetch" "$work/raw"
receipt=$(python -m "$M.fit" "$work" "$work/lock.json")
python -m "$M.score" "$work" "$work/lock.json" "$work/scored.json" --expect "$receipt"
python -m "$M.clocks" "$work/raw" "$work/clocks.json"
python -m "$M.rates" "$work/raw" "$work/rates.json"
python -m "$M.independent" "$work"
```

Only fetch uses the network. The rate follow-up reads the published clock coefficients for the three original assets. The two later studies intentionally use these previously examined dates. Four JSON outputs reproduced byte for byte in a second clean cache on the same Linux machine with Python 3.14.3, NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1 and scikit-learn 1.7.2. The four repeat stages took 25.3, 22.6, 30.6 and 16.2 seconds wall time excluding downloads, installation and the separate scan. Other platforms can differ numerically.

### Related work

[Cross-impact in bitcoin markets](https://arxiv.org/abs/2108.09750) motivates comparing directions and executable costs. [Queue-reactive Hawkes models](https://arxiv.org/abs/1901.08938) combine book state with past order flow. Here the activity model uses only past counts. Queue state enters the price and clearance models separately. [Survival analysis of limit orders](https://arxiv.org/abs/2306.05479) motivates examining time to an event. Here only a displayed-volume threshold can be observed. These studies motivate questions and do not validate this implementation.
