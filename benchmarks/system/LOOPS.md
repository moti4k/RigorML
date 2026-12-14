# When does more search help?

[Home](../../README.md) · [Run instructions](#reproduce) · [Interactive results](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-trial-budget.html) · [All evidence](loops)

**Run the strongest available fixed method early.** Keep it eligible while new approaches compete on development data. Longer search improved the average on four high-dimensional datasets. On five complete waveform tasks, a specialized starting point mattered more than the number of trials.

These are two studies of selection rules. Each used three seeds, averaging scores within task before weighting tasks equally. Different seeds share the evaluation examples. Counts of seeds do not establish independent evidence. The workflows used local Python estimators. There was no paired general-agent competition in this release.

Across these nine tasks, comparing the protected paths at 8 and 16 trials gives one improvement, five ties and three declines at the task-mean level. This count describes the two panels above. It cannot establish an expected win rate against another agent.

## Use it on your own data

Use fresh output directories outside source control. The commands below require independent rows, ordered numeric columns, finite inputs, complete labels 0 and 1 and at least three examples per class. Remove identifiers and information unavailable at inference. For grouped observations or a forecast use the [appropriate split](../../GUIDE.md#choose-an-adapter).

```bash
python -m rigorml endurance fit.csv study --target y --independent-rows --budget 4
python -m rigorml progress study
python -m rigorml endurance fit.csv study --target y --independent-rows --budget 16 --predict query.csv
python -m rigorml waveform waves.csv signal --target y --independent-rows --budget 8
```

Inspect `progress` before extending. It compares effective feature caps, held-fold margins and class decisions without loading external grades. Equal decisions can still have different margins. If the next cap repeats a previous recipe, consider a new mechanism on development data. Supply `--expect DIGEST` with the last search receipt to detect tail loss. This audit covers the generic path only.

An extension verifies input, code and previous fold predictions before continuing. Only the requested prefix is used. Use the same environment throughout. Keep folders private because they contain per-example predictions. Each query CSV must match feature order and omit the target. Outputs contain a signed margin and binary decision. Margins are uncalibrated. The printed development score participates in selection. Reserve an independent audit.

## High-dimensional classification

The [NIPS feature selection challenge](https://proceedings.neurips.cc/paper_files/paper/2004/file/5e751896e527c862bf67251a474b3819-Paper.pdf) supplies a difficult setting for training with many features. We used four UCI public validation splits and left out previously explored Madelon. This gives no hidden-test score or competition rank. [Decisions frozen before grading](https://github.com/moti4k/RigorML/commit/58a8e73) · [Measured scores](loops/held.json) · [FLAML](loops/automl.json)

| Balanced accuracy (%) | 1 | 4 | 8 | 16 | FLAML cap 16 |
|---|---:|---:|---:|---:|---:|
| Arcene | 71.19 | 73.65 | 75.89 | 75.89 | 82.52 |
| Dexter | 92.33 | 92.89 | 93.11 | 92.89 | 91.11 |
| Dorothea | 80.45 | 80.94 | 82.97 | 84.88 | 78.15 |
| Gisette | 95.40 | 97.10 | 97.73 | 97.57 | 97.37 |
| **Mean** | **84.84** | **86.15** | **87.43** | **87.81** | **87.29** |

The 16-trial path involves 192 proposals across four tasks and three seeds, with 576 inner fits plus validation refits. Rank columns by squared point-biserial association, scale and clip using each fit fold. Start with ridge and ExtraTrees, then four random-feature variants. Subsequent trials vary feature count and regularization around development leaders. Three stratified folds share training examples. Promote a candidate if it wins at least two folds and its pooled gain exceeds the greater of 1/n and the fold gain standard deviation divided by √3. This heuristic offers no statistical guarantee. The optional F1 mode uses the same fixed zero threshold and was outside this study.

Greedy selection of the largest pooled development score on the same path scored **87.69%** at 16. The difference of 0.12 percentage points is small and varied by task. Only Dorothea improved from 8 to 16. The [FLAML 2.3.6](https://github.com/microsoft/FLAML) reference had the same split generator, objective, seeds and maximum iterations, its own preprocessing and a two-estimator search space. Wall time, search space and effective fit counts can differ. Arcene strongly favors that reference.

### A controlled architecture experiment

[Divisive normalization](https://pubmed.ncbi.nlm.nih.gov/22108672/) motivated a local gain-control experiment. A random 96-unit tanh layer feeds a ridge model alongside the original inputs. Each unit takes its six strongest absolute co-activation neighbors from the fit split. The diffusion variant blends in 35% neighboring activity. The normalization variant divides by the square root of 0.2 plus neighboring mean squared activity. Test each switch separately with matched projection weights.

| Fixed recipe | Projection | Diffusion | Normalization | Both |
|---|---:|---:|---:|---:|
| Mean balanced accuracy (%) | 85.21 | 84.98 | 85.64 | 85.32 |

Combining both interventions gave a smaller gain than normalization alone. This is a bounded implementation experiment. Scientific novelty and transfer to other domains remain open.

## Complete waveforms

Five additional UCR tasks use their provided train/test partitions. Each row represents an entire observed signal. The specialist is a deterministic bank of local contrasts on levels and first differences, fitted thresholds and a logistic readout. It shares a general idea with [MiniRocket](https://arxiv.org/abs/2012.08791). See [actual transforms](../../ml_system/repair.py). A separate three-fold comparison against this specialist uses the same folds as each generic path. The guarded choice retains it unless the challenger passes the rule above. The extra specialist costs three development fits per seed plus a refit when needed. [Frozen choices](https://github.com/moti4k/RigorML/commit/d94fe17) · [Test scores](loops/waveform-held.json)

| Balanced accuracy (%) | Fixed specialist | Generic at 16 | Protected at 8 | Protected at 16 |
|---|---:|---:|---:|---:|
| HouseTwenty | 97.00 | 84.75 | 97.00 | 97.00 |
| SemgHandGenderCh2 | 81.23 | 87.03 | 87.03 | 87.03 |
| ShapeletSim | 88.89 | 49.81 | 88.89 | 88.89 |
| Wafer | 99.92 | 98.26 | 99.92 | 99.28 |
| WormsTwoClass | 73.48 | 60.98 | 73.48 | 73.48 |
| **Mean** | **88.10** | **76.17** | **89.26** | **89.14** |

Ten of 77 WormsTwoClass test rows match training features byte-for-byte at float32 precision. Removing all such rows yields **87.43%** fixed, **75.31%** generic at 16 and **88.47%** protected at 16. Other panels had no such exact matches. This check cannot exclude shared subjects, related measurements or near duplicates. Five complete binary panels were used. Two further downloads did not yield valid archives, and a third dataset had missing values. Performance on real forecasting remains unmeasured by this experiment.

## Learning across tasks

```bash
python -m rigorml advisor fit.csv --family stable-origin --kind table --target y --independent-rows
python -m rigorml advisor fit.csv --family stable-origin --kind table --target y --independent-rows --memory private-history --learn
python -m rigorml lineage local-registry
```

Use stable family names across related datasets. Use `--kind series` for complete numeric waveforms of at least ten steps. The first call uses a cross-fitted linear model. The optional learning pass evaluates all eligible accuracy alternatives and records aggregate development results in a dedicated local folder. Reuse that folder on later tasks. Prior evidence should exclude held sources, their aliases and derivatives. The built-in archive and local CSV runs use different source fingerprints, so preserve family exclusions explicitly. Omit the advisor if the archive conflicts with a blind evaluation.

The [advisor](../../ml_system/advisor.py) predicts method gains from dimensions, error rate, confident mistakes and worst recall. A retrospective [64-to-36 transfer](loops/routing-results.json) gave 77.97% accuracy for a learned first pick, 78.01% for a fixed specialist and 78.64% for evaluating all alternatives locally. The first pick won 7, tied 22 and lost 7 against the specialist. It can prioritize a trial. It has no authority to replace the control.

The [policy replay](loops/registry.json) compared four changes using three research sources, then five different source IDs per round, 640 charged paired fits plus 48 research fits. The replay used the contest rule. Every change started from the retained version. Existing exposure disallows promotion. The [trace](loops/trace.json) follows the actual arrays and recipe names, ignoring run-specific file metadata.

| Level | Changed trial order or recipe | Changed model set | Changed final prediction | Improved score |
|---|---:|---:|---:|---:|
| Knowledge | 1 | 0 | 0 | 0 |
| Skill preferences | 1 | 1 | 0 | 0 |
| Coordination | 3 | 3 | 3 | 3 |
| Proposal priorities | 0 | 0 | 0 | 0 |

For coordination the normalized paired gain was 0.00900. Its lower 95% resampling bound across five source IDs was 0.00055, below the required 0.002. Normalization uses the signed score difference divided by the sum of absolute scores. All four policies stayed unchanged. Next, inspect the candidate sets before allocating further runs and compare genuinely different mechanisms on new families. A local replay can diagnose how the update works without proving continual improvement.

## Execution

[Order data](https://huggingface.co/datasets/predict-quant/poly-btc-orderbook) · [Event definitions](https://docs.polymarket.com/market-data/realtime-data) · [Source hashes](loops/markets.json) · [Queue results](loops/queue.json) · [Cross-venue results](loops/venues.json)

Forty archived five-minute Polymarket BTC markets supplied 16 training windows on March 19 and 23 and 24 later windows on March 24–26, 2026. Take the first observed book leg. At five-second grid times use only signal-time book features. Keep the tape order and prevent late timestamps from moving the observation clock backwards. Actual receipt times are missing. Require a still available bid on arrival and no gaps over 600 ms in the two-second observation window. Exclude stale, missing, moved and censored cases before scoring. A touch needs one unit of same-price SELL volume. The stricter proxy requires enough volume to clear the shown bid queue plus one unit. Unknown queue priority, hidden changes, cancellations, print-side semantics and missed events limit the estimate.

| Assumed delay | Usable / 1,224 | Touch | Queue proxy | Negative 1s markouts | Prior Brier | Logistic Brier |
|---|---:|---:|---:|---:|---:|---:|
| 250 ms | 687 | 338 | 27 | 6 | 0.038349 | 0.038114 |
| 550 ms | 465 | 237 | 18 | 1 | 0.037392 | 0.036646 |

The logistic model uses bid, spread, log sizes, imbalance and elapsed fraction of the window. Predictions are conditional on coverage and an unchanged bid. At 250 ms the mean midpoint one second after the proxy event was 0.00907 probability units above the bid. These are selected, sparse observations with no confirmed fills, exits or fees. Different delays also select different observations. No profitability estimate follows.

A second trial asks whether [Bybit trades](https://public.bybit.com/trading/BTCUSDT/) improve a Binance Futures midpoint forecast, inspired by [cross-impact research](https://arxiv.org/abs/2108.09750). Train March 19–20 and evaluate March 21–22, 2026. On 33,731 later rows, predicting the one-second change after 250 ms, adding signed flow reduced mean squared error from 0.362854 to 0.362826 in squared basis points. With another 500 ms it rose to 0.362856 and at 1,000 ms to 0.362856. This signal was too timing-sensitive for deployment. Repeated timestamps within a market are dependent. Both studies are historical, with no account access or orders.

## Reproduce

From the checkout run `python -m benchmarks.release.iteration` to check selection receipts and print aggregate curves without fitting. Add `report.html` for a portable report. See the [reading ledger](loops/reading) and [review protocol](../../skills/ml-research/references/fieldwork.md). The ledger records a gap for social posts. A recorded lead has no measured effect.

For a new run use a clean directory, verify dataset terms and cap BLAS threads. The source drivers pin input hashes. Candidate execution used Python 3.11.15 and scikit-learn 1.7.2. The standard local environment uses Python 3.12. Floating point libraries can change digests. Save your printed seals before grading. The same search must resume on unchanged code and inputs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.system.endurance_trial data/nips runs/tab --download
python -m benchmarks.system.endurance_trial data/nips runs/tab --grade-lock "$TAB_SEAL"
python -m benchmarks.system.waveform_trial data/series runs/series --download
python -m benchmarks.system.waveform_trial data/series runs/series --grade-lock "$SERIES_SEAL"
python -m benchmarks.system.advisor_trial runs/advisor
```

Set `TAB_SEAL` and `SERIES_SEAL` to the corresponding printed hashes. For the external baseline, use a separate environment with `flaml[automl]==2.3.6`. Run `python -m benchmarks.system.endurance_auto data/nips runs/auto` and repeat with `--grade`. For recursive evaluation follow [Lab](LAB.md#learn-across-tasks), use [the replay builder](endurance_registry.py) and run `python -m rigorml evolve run REGISTRY PLAN --replay`. The source layouts for this replay require the prior pilot, wave and OpenML fit inputs. Published outputs keep only aggregate evidence.

The market scripts download large public archives. Check available disk first. Generating matching Binance Parquet files requires the [quote preparation](CROSSING.md) with the recorded pandas 2.3.3 and PyArrow 22.0.0 environment. The driver stops on different file hashes.

```bash
python -m benchmarks.system.market_trial data/market runs/queue.json --download
python -m benchmarks.system.btc_horizon data/books runs/horizon.json --download
python -m benchmarks.system.market_trial data/market runs/pair.json --books data/books --download
```
