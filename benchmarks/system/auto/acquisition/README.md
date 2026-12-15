# How much is another measurement worth?

[Use the planner](../../../../SOURCES.md) · [Peer protocol](PROTOCOL.md) · [Seasonal transfer protocol](TRANSFER.md) · [Full peer results](results.json) · [Full transfer results](transfer.json)

**The most useful change in the demand study used counts already on hand.** In the air study nearby stations helped, but five extra hours of delay removed most of the benefit. The two-asset risk study gave no stable reason to obtain a peer feed.

## Separate reporting from information

Lower RMSE is better. The control includes availability. Gain is control minus candidate. Intervals use 5,000 circular block draws, moving the sites or assets together, with Bonferroni adjustment for two domains per period. The last column moves the measurement further into the past. Each period uses the same eligible rows across methods.

| Outcome and period | Rows | Control | With peer | Gain interval | Delayed peer |
|---|---:|---:|---:|---:|---:|
| PM2.5 six hours ahead, first | 101,671 | 53.7655 | 52.4018 | 0.798 to 1.965 | 53.6427 |
| PM2.5 six hours ahead, later | 101,154 | 53.7327 | 52.2004 | 1.013 to 2.106 | 53.6165 |
| Log weekly risk, first | 208 | 0.48402 | 0.48685 | −0.01115 to 0.00622 | 0.49207 |
| Log weekly risk, later | 142 | 0.47940 | 0.47680 | −0.00386 to 0.00968 | 0.48102 |

Across the twelve sites the earlier median peer improved eleven stations and the later median improved all twelve. On the later period local weather and peers together reached 51.6326 in an exploratory comparison. Downweighting disagreement added to the peer model gave 52.2127. Retain the simpler peer control for replication.

For BTC and ETH both observations on a date share a time block. The later sample covers just 71 weekly dates. The activity variant reached 0.4823 on that period. These series were used in previous research. Daily reference prices, publication delays and historical revisions are unsuitable to infer fills, latency advantages or profit.

## Test a transfer from competition code

[Ten files](m5.json) from [M5 methods](https://github.com/Mcompetitions/M5-methods) cover Accuracy ranks 1, 2, 4 and 5. The static review parsed 163 code units, skipped 11 and could not parse one. Among 13 file and mechanism pairs, seven lack a matched term, two have one and four have no description to compare. The comparison covers notebook Markdown or a module docstring only. Synonyms, helper functions, external writeups and comments need human review. Rank belongs to the whole solution.

The shifted rolling windows prompted a test of seasonal levels. Motivated by the distinction between [additive and multiplicative seasonality](https://otexts.com/fpp3/holt-winters.html), we added a bounded rescaling of the last known deviation. This is a separate hypothesis. The comparison makes no claim that the M5 participants used this exact formula.

| Hourly bike rentals | Rows | Seasonal level and last deviation | Add rescaled deviation | Gain interval | Weather mask | Add past weather to mask |
|---|---:|---:|---:|---:|---:|---:|
| Jan–Jun 2012 | 4,358 | 50.3889 | 47.1901 | 1.932 to 4.596 | 49.9853 | 50.2654 |
| Jul–Dec 2012 | 4,376 | 54.3536 | 49.2530 | 2.219 to 9.508 | 54.3576 | 54.0710 |

Both comparisons use the same fixed ridge recipe. Intervals adjust for four contrasts across periods. The rescaled deviation reduced later RMSE by 9.38%. Past weather hurt on the first period and helped on the second. Its gain intervals were −0.571 to −0.059 and 0.104 to 0.465. The two mechanisms together reached 49.1173 later, an exploratory result. Outcomes within each test period become available as inputs one hour later. This measures a rolling one-step task. It does not evaluate a forecast of the entire half-year issued on day one.

Inputs use historical archives with assumed observation clocks. All studies are retrospective, with expanding refits and frozen predictions. Conditional intervals exclude training variation and future shifts. A small ridge comparison cannot establish the best possible model, causality or generality across tasks.

## Does the seasonal correction travel to Seoul?

The [geographic replication](SEOUL.md) uses [Seoul Bike Sharing Demand, UCI](https://doi.org/10.24432/C5F62R), a new location chosen after seeing Washington's scores. We kept the formula and refit the coefficients. [Full results](seoul.json) include 4,392 subsequent hours.

| Period in 2018 | Basic lags and calendar | Add level and last deviation | Also rescale the deviation | Gain interval for rescaling |
|---|---:|---:|---:|---:|
| June–August | 228.00 | 191.50 | 178.46 | 4.85 to 20.74 |
| September–November | 199.96 | 212.44 | 196.87 | −9.37 to 37.07 |

Both point estimates favored rescaling over the intermediate model. The second interval includes zero, failing the locked criterion. The simple baseline is competitive there.

A [post-hoc breakdown](seoul-slices.json) found that 247 of the last 2,184 hours were marked as nonfunctioning. Those hours account for 90.57% of the reduction in **summed squared error** versus the intermediate model. On the other 1,937 hours, the simplest model scored 184.41 and the corrected model 187.30. The realized service flag entered analysis only after prediction. For a new location request schedules as announced, cancellation times and an independent period containing both types of operation. Compare their availability alone and allow unannounced downtime.

Run from the root with a new directory and the core environment. The [replication code](seoul.py) accepts only date, hour and counts. Keep both receipts to verify the [follow-up analysis](seoul_audit.py).

```bash
out=.rigorml-runs/geography
mkdir -p "$out"
curl -fsSL https://archive.ics.uci.edu/static/public/560/seoul+bike+sharing+demand.zip -o "$out/seoul.zip"
module=benchmarks.system.auto.acquisition
ticket=$(python -m "$module.seoul" freeze "$out/seoul.zip" "$out/run")
result=$(python -m "$module.seoul" assess "$out/seoul.zip" "$out/run" --expect "$ticket")
python -m "$module.seoul_audit" "$out/seoul.zip" "$out/run" --expect "$result"
```

## Can an apparent signal be a clock mismatch?

[Read the Polymarket timing study](TAPE.md). The apparent gain from trades shrank at matched observation times. All 41,591,670 book changes shared the collection timestamp of their parent snapshot.

## Reproduce

Use the repository root with Python 3.12 and [core dependencies](../../../../ml_system/requirements.txt). Obtain the archives only for permitted uses. We derived hourly panels from [Zhang et al., Beijing Multi-Site Air Quality](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) and [Fanaee-T, Bike Sharing](https://doi.org/10.24432/C5W894), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Review [Coin Metrics snapshot terms](https://github.com/coinmetrics/data/tree/f1a36afb962731c387bb03982758ab0103063da5) separately. Raw inputs and model outputs stay local.

```bash
out=.rigorml-runs/acquisition
mkdir -p "$out/raw"
curl -fsSL https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip -o "$out/raw/air.zip"
curl -fsSL https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip -o "$out/raw/bike.zip"
for asset in btc eth; do
  curl -fsSL "https://raw.githubusercontent.com/coinmetrics/data/f1a36afb962731c387bb03982758ab0103063da5/csv/$asset.csv" -o "$out/raw/$asset.csv"
done
module=benchmarks.system.auto.acquisition
panel=$(python -m "$module.study" freeze "$out/raw" "$out/peer")
python -m "$module.study" assess "$out/raw" "$out/peer" --expect "$panel"
ticket=$(python -m "$module.transfer" freeze "$out/raw/bike.zip" "$out/bike")
python -m "$module.transfer" assess "$out/raw/bike.zip" "$out/bike" --expect "$ticket"
```

Keep the two receipts outside the run directories before assessment. Use fresh directories for each refit. Compare `results` numerically across machines. Low-order differences can change hashes. Source and forecast files are fingerprinted. A changed input snapshot requires a separate study.

For the optional static scan inspect the [roster](../../../campaign/source-repositories-m5-20261210.json) and source terms. Place copies of those ten exact revisions in `$out/code` named by zero-based roster position, keeping each original extension. Run `python -m benchmarks.system.auto.acquisition.m5 "$out/code" "$out/scan.json"` and compare against `m5.json`. The scanner never executes the source.
