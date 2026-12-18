# Which changes survive a new period?

[Forecasts and tabular boosting](BOOST.md) · Compare the issue clock, encoding, residual target and frequency of feedback on eight development datasets.

[Use the research workflow](../../../RESEARCH.md) · [30-task predictions and costs](archive30/results.json) · [Time split audit](risk/audit.json) · [Weekly replication](risk/weekly.json)

**Preserve the independent model.** The guide helped on average across the selected classification tasks. A development winner lost on later cryptocurrency data. A second forecasting study improved on the weekly baseline, yet its last feature hurt. Different observations call for different changes.

## 1 · One general program per condition

Four fresh Codex sessions each wrote a single program for classification of univariate series. All 120 fits used the supplied train and test splits of [30 selected datasets](archive30/tasks.txt) from the [time series classification archive](https://www.timeseriesclassification.com/). The grader kept the labels, and the authors did not get individual dataset names. We scored each dataset once. The request to use an analogy is a prompt intervention. It does not establish that the generated mechanism was novel.

| Context | Mean accuracy | Wins / ties / losses vs task alone | CPU seconds, 30 fits | Equal weight per group |
| --- | ---: | ---: | ---: | ---: |
| [Task alone](archive30/plain.txt) | 83.19% | reference | 30.95 | 87.08% |
| [Short RigorML guide](archive30/minimal.txt) | 84.19% | 15 / 4 / 11 | 32.64 | 87.79% |
| [Guide and three papers](archive30/evidence.txt) | 84.14% | 16 / 5 / 9 | 30.57 | 87.65% |
| [Guide and analogy request](archive30/analogy.txt) | 84.25% | 13 / 4 / 13 | 11.51 | 88.41% |

The predeclared contrast was **guide and papers vs task alone**. The difference was +0.95 percentage points by dataset and +0.57 points after pooling the three Cricket axes and six Phalanx variants into two groups. A descriptive paired 95% bootstrap interval on the 23 groups spans −1.34 to +2.47 points. The papers arm was slightly below the guide alone. The paper hints do not have a demonstrated independent benefit here. OliveOil gained 13.33 points and Herring lost 12.50. Inspect these extremes before transferring the policy.

The [article notes](archive30/hints.json) concern [ROCKET](https://arxiv.org/abs/1910.13051), [MiniRocket](https://arxiv.org/abs/2012.08791) and [MultiRocket](https://arxiv.org/abs/2102.00457). The independent solution also used dilated filters. Different programs changed pooling, kernels and combination rules together. The paired test compares complete programs. The archive is public, related tasks can remain, and training history of the agent is unknown. A single author per arm cannot estimate generation variability. A new task family and repeated authors would be stronger tests.

[Prompt registry](archive30/registry.json) · [Source hashes and session costs](archive30/authors.json) · [Dataset hashes](archive30/hashes.txt) · [Grader](archive30/evaluate.py)

### What contributed to the 84.25% result?

We ran [four controlled changes](archive30/components.py) to the same [program](archive30/analogy.txt) after examining its results. Each row compares the full program against one alternative. Every comparison uses the original labels again. Treat these 120 fits as exploratory.

| Alternative | Accuracy | Full minus alternative, points | Full wins / ties / losses | 95% interval by family, points |
| --- | ---: | ---: | ---: | ---: |
| Drop the first-difference bank | 83.65% | +0.59 | 10 / 10 / 10 | [−0.19, +2.35] |
| Replace differences with levels of matched length | 83.56% | +0.68 | 13 / 8 / 9 | [−0.52, +2.64] |
| Remove the separate raw waveform kernel | 84.33% | −0.08 | 7 / 14 / 9 | [−0.22, +0.24] |
| Give the kernel scores equal weights | 83.73% | +0.52 | 14 / 10 / 6 | [−0.38, +1.49] |

The second row preserves the filter draws, quantile levels and feature count by using the series from the second sample onward instead of adjacent differences. This isolates the representation more closely than deleting half the feature banks. For a new task, test differences if local change should matter. Compare against levels alone and inspect tasks with strong measurement noise. The waveform kernel had little average impact. These effects overlap and cannot be added.

The point differences give equal weight to each dataset. The intervals resample 23 groups with equal weight per group, 10,000 draws and no multiplicity correction. All include zero. Inspect [individual scores and prediction digests](archive30/controls.json) and [both averages](archive30/deltas.json). The index records the four contrasts with their shared parent and excludes all four when any constituent dataset is named as a holdout.

### Does the choice transfer?

We fixed a [follow-up](archive30/transfer.py) on ten additional [UCR datasets](archive30/later.json). There were no replacements or failed fits. The primary comparison asked whether the first-difference bank helped against a matched bank of levels. The original programs and settings were frozen. One vote per dataset, 10,000 paired bootstrap draws, seed 42. A 95% interval containing zero keeps the technique optional.

| Frozen program | Mean accuracy | CPU seconds for ten fits |
| --- | ---: | ---: |
| Full analogy program | 72.63% | 5.09 |
| Matched bank of levels | 73.27% | 5.22 |
| Independent program | 74.12% | 14.64 |
| Without the waveform kernel | 72.77% | 5.31 |

The first-difference effect went from +0.68 points on the initial panel to **−0.64 points** on the ten additional datasets. Four wins, one tie and five losses. The paired interval was [−2.57, +1.20] points. The full program also trailed the independent one by 1.49 points. That secondary comparison is sensitive to Earthquakes, where the independent solution won by 19.42 points. No advantage is established in either direction.

The [index](../../../ml_system/observations.py) now carries both comparisons on the same method card. The source graph marks the later measurement as `retested`. The two retested methods have status `unconfirmed_transfer`. The exclusion guard covers all named tasks. The remaining two controls have only exploratory measurements. These are additional datasets from a known archive, with no assurance of independence or absence from model pretraining.

Inspect [aggregate results](archive30/later-summary.json). From the repository root, recompute them offline with `python -m benchmarks.system.auto.archive30.transfer`. For refits on the Linux worker, see the requirements below and use a new directory. Omit the download if the matching archives are already available.

```bash
r=.rigorml-runs/transfer
python -m benchmarks.system.auto.archive30.transfer --download "$r/raw"
python -m benchmarks.system.auto.archive30.transfer "$r/raw" "$r/results"
```

### A different family of recordings

On [15 multivariate problems](multichannel/README.md), always taking the guide program improved one panel and hurt the next. A train-only comparison against the independent program gained 2.72 and 2.23 accuracy points on average with strict arithmetic. Both intervals touch zero. Selection required extra fits. The report preserves an initial rounding error, the corrected rule and a second model using cross-channel information.

## 2 · Nine strategies and one revision decision

Target the logarithm of the root mean square of the next seven daily percentage log returns. The inputs are 56 past returns of BTC and ETH in each direction. The [data contract](risk/design.py) uses disjoint weekly targets from daily PriceUSD observations of the [Coin Metrics snapshot](https://github.com/coinmetrics/data/tree/f1a36afb962731c387bb03982758ab0103063da5). Each strategy received one independent call. We used the poorest of the first nine development averages as the starting point for two matched follow-ups. The development set had 105 weeks in 2023–24. The 72 later target weeks were scored after the programs were fixed and the models were refit through development.

| Strategy | Development RMSE | Later RMSE |
| --- | ---: | ---: |
| Independent | 0.47274 | 0.49325 |
| First principles | 0.48060 | 0.48692 |
| Evidence | 0.49214 | 0.48479 |
| Opposing assumption, **selected** | **0.47150** | **0.49897** |
| Analogy | 0.47640 | 0.49222 |
| Mathematics | 0.47198 | 0.49698 |
| Error analysis | 0.48576 | 0.49585 |
| Reproduction | 0.49476 | 0.48424 |
| Combination | 0.48323 | 0.48423 |
| Refine reproduction | 0.47500 | 0.48306 |
| Change its premise | 0.47236 | 0.49628 |

The development winner's later RMSE rose by 0.00572 relative to the independent program. The premise change took 16.3 author seconds and lost to refinement at 14.5 seconds despite its better development score. The tempting 0.48306 is a post-hoc observation. The assets share dates, so this is one paired history. Both the evidence and reproduction conditions drew on [Corsi's heterogeneous autoregression](https://statmath.wu.ac.at/~hauser/LVs/FinEtricsQF/References/Corsi2009JFinEtrics_LMmodelRealizedVola.pdf). Daily closes offer a different measurement than intraday realized variation.

[Initial prompts](risk/registry.json) · [Revision inputs](risk/revision.json) · [Development choice](risk/freeze.json) · [Source hashes and costs](risk/authors.json) · [Later scores](risk/audit.json)

## 3 · One change at a time

The [weekly study](../../../examples/research/weekly.py) uses three more assets on overlapping market dates. It evaluates a concrete transfer hypothesis and shares market conditions with study 2. Pool LTC, XRP and DOGE using one ridge model, fixed regularization and training-only scaling. Keep all assets at one timestamp together. Use 287 fit weeks, 95 development weeks, 97 later weeks and two one-week gaps. Train coefficients on fit only, with new trailing inputs at each prediction.

| Inputs | Development RMSE | Later RMSE |
| --- | ---: | ---: |
| Previous seven days | 0.60726 | 0.51144 |
| Previous 1, 7, 28 and 56 days | 0.57376 | 0.47798 |
| Same plus two downside shares, **selected** | **0.56932** | **0.47950** |

The frozen choice reduced later RMSE by **6.25%** against weekly history. A paired bootstrap of 1,000 circular samples of five-week blocks gave an absolute improvement interval of [0.01447, 0.04993] conditional on these fits. The multiple horizons supplied the gain. Adding the share of squared negative returns, motivated by [Patton and Sheppard, p. 685](https://public.econ.duke.edu/~ap172/Patton_Sheppard_REStat_2015.pdf#page=3), increased later RMSE by 0.00151 against the same multiscale model. This daily proxy does not identify signed intraday jumps.

The 43 outcomes outside the fit target deciles had RMSE 0.91786 for the selected method vs 0.35172 for the other 248. This is a retrospective diagnosis. The target quantile is unknown at prediction time. Price revisions, publication times, execution and returns were not tested.

## 4 · Five seconds with a receipt clock

[Replay on eight asset-days](receipt/README.md) · A fixed BTC and ETH queue rule had a positive midpoint move on each file. With displayed spreads and assumed fees its mean result was −0.28748 bp per matched clock. Ignoring arrival would have changed 233 actions on common histories. Inspect the stale-signal control and the cases without measurable exits before drawing conclusions.

## 5 · Does task history improve the next fit?

[Transfer experiment](history/README.md) · On 14 new tables, the nearest historical tasks changed one choice. Its effect reversed with the split. RigorML kept the independent schedule. The full four-model comparison costs more and includes failures.

## 6 · When could a passive order trade?

[Quotes and aggregate trades](passive/README.md) · Estimated opportunities fell from 14,191 to 63 when the threshold included displayed depth. The primary probability check split between BTC and ETH and had four positive events. The test does not measure actual fills.

## 7 · What happens when AutoML gets more time?

[Eight other tables and FLAML](history/comparator/README.md) · Four iterations gave a very cheap baseline. With forty iterations the comparison reversed. Inspect both budgets and the per-task losses.

## 8 · Should AutoML join an ensemble?

[Twenty more tables under one CPU cap](compute/README.md) · The hybrid beat FLAML on 15 of 20 tasks, then on eight after changing the split seed. Both intervals include zero. Inspect time spent, the matched single-model control and the influence of one almost perfectly classified dataset.

## 9 · Would more data help?

[Air, weekly risk and rental demand](acquisition/README.md) · A peer signal depended on the observation delay. A seasonal correction helped in both rental periods. The risk comparison remained inconclusive.

## Reproduce

From the repository root, recompute the comparisons in the core environment without running any candidate code.

```bash
python -m benchmarks.system.auto.archive30.evaluate
python -m benchmarks.system.auto.archive30.components
python -m benchmarks.system.auto.risk.evaluate
```

For refitting, inspect the text programs before use. The [runner](roles/runner.py) requires a dedicated Linux worker with bubblewrap, a standalone Python 3.12 and a virtual environment. The study used Python 3.12.13, NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1 and scikit-learn 1.7.2. One numerical thread, 15 CPU seconds and a 3 GiB limit per fit. Download public data only where permitted. The archive grader needs a fresh result directory.

```bash
r=.rigorml-runs/replay
python -m benchmarks.system.auto.archive30.fetch "$r/raw"
python -m benchmarks.system.auto.archive30.evaluate "$r/raw" "$r/results"
python -m benchmarks.system.auto.archive30.components "$r/raw" "$r/controls"
for asset in btc eth; do
  curl -fsSL "https://raw.githubusercontent.com/coinmetrics/data/f1a36afb962731c387bb03982758ab0103063da5/csv/$asset.csv" -o "$r/raw/$asset.csv"
done
python -m benchmarks.system.auto.risk.evaluate "$r/raw"
```

For the three additional assets follow the [weekly example](../../../RESEARCH.md#run-an-actual-experiment). The two author panels used 4 and 11 fresh sessions with the same model and effort within each panel, with 155 seconds and 24,000 gross tokens budgeted per response. Recorded input plus output was 42,077 and 108,322 tokens respectively, with 109.7 and 193.9 seconds summed across calls. Generation, data transfer and human review are separate from fit CPU time. The registrations describe the original collectors. The public evaluators replay the frozen programs without a model account. This is a local study, with no official MLE-bench score or live trading result.
