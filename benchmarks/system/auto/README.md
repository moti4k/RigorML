# Can we reproduce the decision?

[Use the runner](../../../AUTO.md) · [Task results](routes.json) · [Quote results](results.json) · [Source census](coverage.json)

[Select the next experiment](shortlist/README.md) · Compare a frozen order with every omitted method and check the stability of the final choice on two training histories.

[Recover an invalid split](recovery/README.md) · Revisit two existing model choices with repeated subjects and delayed outcomes.

[Forecast corrections](interactions/README.md) · Follow a seasonal error hypothesis from 30 candidates through two transfer tests. The trial includes all failures and a record of every paired comparison.

[Two venues and four clocks](venues/README.md) · Distinguish event intensity, price response, volume clearance and conditional adverse selection.

## Open-ended experiments

[Study 07](OPEN.md) compares a conservative choice, direct selection, original kernel models and mixtures. Its 16 datasets and 48 splits are separate from the seven workflow checks below. [Bring a custom forecast](../../../OPEN.md) or inspect the experiments with `python -m rigorml auto graph`.

[One researcher or a team?](roles/README.md) compares a continuing Codex session with two independent specialists and a lead under matched caps. [The shorter entry skill](forward/README.md) has a separate three-task pilot.

## Seven workflow checks

We froze all seven choices before scoring the batch. Four steps were common to every run. Declare the unit and split, screen alternatives, save the selected forecasts, then retrain and compare the predictions before reporting. A repeat verification produced the same result file. The cap was three trials per task except five for the factory case, for a total of 23. The starter can itself be a selected model or blend. These are engineering checks on familiar inputs.

| Task | Split | Metric | Starter | Chosen | Changed predictions |
| --- | --- | --- | ---: | ---: | ---: |
| Factory defects | Batch | Log loss | 0.26261 | **0.24302** | 368 |
| Seasonal reading | Time with gap | RMSE | 1.12562 | 1.12562 | 0 |
| Freight notes | Row | Log loss | 0.48886 | 0.48886 | 0 |
| Sensor window | Row | Log loss | 0.28248 | 0.28248 | 0 |
| Item relevance | Slate | NDCG@10 | 0.87373 | 0.87373 | 0 |
| Wisconsin | Row | Log loss | 0.05459 | 0.05459 | 0 |
| Digits | Row | Log loss | 0.12323 | 0.12323 | 0 |

Only the synthetic factory example changed predictions. Its generative equation includes a feature interaction. The selected model combined an interaction candidate and the starter. The first five datasets are synthetic. Wisconsin and Digits are bundled with scikit-learn. The row splits establish neither clinical suitability nor performance on new writers. This panel has no head-to-head agent baseline.

```bash
python -m benchmarks.system.auto.routes .rigorml-runs/routes
python -m benchmarks.system.auto.routes .rigorml-runs/routes --expect RECEIPT
```

Run from the repository root. Supply the receipt printed on the last line of the first command. Receipt hashes differ between runs because they include elapsed search time. Rerun the second command to compare against your own saved result.

### What changed in retrieval?

The initial unfiltered top four contained **12 of 28** slots from the Quant, Execution or Prediction markets sections for seven nonfinancial tasks. A repeated pass used the same task cards and kept the same predictions. It drew from relevant implementation categories, a primary paper and a separate analogy search. None of the 28 slots now point at those three method categories. For example, freight notes now lead to a text classification paper and a log-ratio experiment. See `unrestricted` and `sources` in [routes.json](routes.json). This count measures a routing constraint. We have no downstream uplift estimate for this change. A new task family is required to test that.

## Five-second order book check

[Preregistered protocol](PROTOCOL.md) · [Input hashes](inputs.json) · [Task card](../../../examples/auto/market.json) · [Archive](https://huggingface.co/datasets/predict-quant/binance-future-orderbook/tree/b8590b83452d7a32fbb274ff7741b6db000b3984)

We used 36 archived files across four instruments. Each had three fit files, two for selection and four for evaluation. All four decisions and action arrays were sealed before any held-out scoring. The fit used 68,969 observable labels in total. The four models did not share training labels. The primary metric is mean modeled basis points per matched opportunity, averaging file means equally within instrument. A no-action decision contributes zero. The delayed rule pays the displayed spread on each crossing and a hypothetical 0.5 bp fee per leg.

**All four choices were to abstain.** The linear non-control had the highest development mean by deterministic tie order but took zero actions both during selection and during evaluation. This is a degeneracy of the cost hurdle. It cannot count as evidence for trading. The original receipt retains that label. New run reports also name the strongest rule that reached the declared minimum activity, separately from selection.

The following diagnostic is the predeclared queue rule at absolute imbalance ≥0.6. It was never promoted using evaluation scores.

| Asset | Matched opportunities | Actions | Unresolved actions | Midpoint | After spread | After fee | 750 ms delay with fee |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BTC | 32,292 | 13,694 | 345 | +0.1120 | +0.1056 | −0.3170 | −0.3442 |
| ETH | 32,287 | 13,043 | 39 | +0.1127 | +0.0928 | −0.3104 | −0.3407 |
| SOL | 21,905 | 5,607 | 0 | +0.1152 | −0.2045 | −0.4617 | −0.4910 |
| XRP | 30,389 | 9,039 | 31 | +0.1158 | −0.1083 | −0.4034 | −0.4256 |

- **Coverage.** From 23,229,922 raw observations, 21 repeated or backward observations were dropped in arrival order. The preceding ambiguous clocks were invalidated and their segments broken. No file overlaps remained. Some file labels span several calendar days. There were 145,387 scheduled audit clocks. Of these, 27,327 lacked continuous history, and 1,187 further clocks could not be resolved under both delays. The common set of 116,873 is conditional on observable future quotes. The large gaps on SOL and XRP can bias comparisons.
- **Costs.** The signed midpoint diagnostic was positive on all 16 asset-file combinations. It became negative on all 16 after costs. SOL and XRP lost their mean advantage to spread alone. Two positive ETH blend actions and one positive SOL flow action offer too little support for extrapolation. Extra delay and higher fees were separate stresses on the same decisions.
- **Limits.** Four common evaluation dates are dependent across instruments. No execution receipts, impact, borrow, funding, liquidation, fill probability or portfolio returns are measured. Inspect receipt times and actual trade prints on new periods before drawing execution conclusions.

```bash
python -m benchmarks.system.auto.books .rigorml-runs/books --download --workers 2
python -m benchmarks.system.auto.panel prepare .rigorml-runs/books .rigorml-runs/quotes
python -m benchmarks.system.auto.panel freeze .rigorml-runs/quotes
python -m benchmarks.system.auto.panel grade .rigorml-runs/quotes --expect RECEIPT
```

Only the first command needs network access. Remove `--download` to verify a local copy. Allow several GiB for original files and derived snapshots. Use the final hash from `freeze` on your machine. The published panel receipt starts with `a33c62b2c984`. `grade` checks the code and library versions, input hashes, all four stored decisions and a cold refit before grading. The public file contains aggregate measurements and hashes. The data and predictions stay local.

## Adding trade volume

[Follow-up design](TRADES.md) · [Binance public data](https://github.com/binance/binance-public-data#futures) · [Daily hashes](trades.sha256) · [Paired result](prints.json)

We reused the ETH periods and the earlier tree because ETH had the most development actions. The archive contained 15,521,446 aggregate records. After aligning to the observed depth intervals, 11,971,830 records contributed to the signed increments. Every file passed its SHA-256 and within-file ID checks. The 250 ms trade-reporting lag is assumed. The base execution delay is independently set to 250 ms.

| Same 32,287 matched clocks | Depth | Depth plus signed quantity | Difference |
| --- | ---: | ---: | ---: |
| Matched actions | 96 | 132 | +36 |
| Net bp per clock | −0.006055 | −0.004742 | +0.001313 |
| With 750 ms entry delay | −0.005632 | −0.004451 | +0.001181 |
| With 2 bp per side | −0.015310 | −0.017034 | −0.001724 |

The paired change was positive on three of four files. The first file deteriorated. At higher fees the mean change reversed. Both trees lost on every file at the base fee. The frozen policy abstained. The feature met the exploratory filter and needs confirmation on new dates with observed receipt times. These observations were previously inspected. A different number of actions also changes fee exposure, so the increment alone cannot be attributed to improved direction estimates.

After preparing the panel above, use identical package versions and the same prepared ETH stream. Save the hash printed on standard output by the first command for the second. Progress goes to standard error. The current runner refits the depth control alongside the augmented model to check the number of nonzero targets, which the archived control did not record. It retains the original population and clock checks. Use the original revision for historical receipts that pin older code.

```bash
python -m benchmarks.system.auto.prints freeze .rigorml-runs/quotes/ETHUSDT.parquet .rigorml-runs/tape .rigorml-runs/prints --download
python -m benchmarks.system.auto.prints grade .rigorml-runs/prints --expect RECEIPT
```

The optional download reads the nine checksummed public futures archives. The run stops if the control input hash, the training populations, the evaluation clocks or a feature-independent control changes. [Adapt the join to your own data](../../../AUTO.md#join-your-own-trade-tape).

## Source census

`python -m rigorml auto coverage` rechecks both the base archive and its supplement. It validates graph endpoints, notebook hashes, claims, cards and the paired ten-task development records. The [snapshot](coverage.json) separates 85,295 distinct normalized programs, 39,614 programs with a static dependency graph and 146 explicitly annotated solution graphs across 40 contests. The idea index exposes 414 notebook-derived entries. It does not expose every code graph as a reviewed idea.

The larger solution catalog covers 627 contests including directories. Excluding directory links leaves 577 contests with a ranked source, of which 47 have a source for every rank from 1 through 10. The 75 author-reported changes come from 55 reports across 45 contests. Count outcomes separately for public, private and cross-validation panels. A rank applies to a whole entry. An author's notebook rank says nothing about a particular method's contribution. Paper URLs are normalized and deduplicated across two paper catalogs. The audit checks stored metadata and file identities, without fetching new papers or rerunning the archive.
