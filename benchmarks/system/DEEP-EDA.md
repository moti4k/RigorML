# Find the errors worth investigating

[Home](../../README.md) · [Run a scan](#choose-the-split) · [Your predictions](#bring-your-model) · [Results](#what-changed-on-62-datasets) · [Reproduce](#reproduce) · [Agent contract](../../examples/eda/workflow.json)

A weak relationship between one column and the target can hide a strong interaction. A model can also perform well on average while failing on a small, repeatable group. RigorML 1.5 uses predictions made outside the training folds to look for both. It fits one change at a time and records the result of keeping the original.

**Use labeled development rows only.** Keep final evaluation data outside every command below. After choosing a policy, reserve new independent units to evaluate any follow-up changes. Running many policies and taking the highest audit score turns that partition into tuning data.

## Try it locally

Install the [Python environment](../../README.md#run-a-real-experiment) and run these commands from the checkout. The demo needs no downloads.

```bash
python -m rigorml eda demo .rigorml-runs/eda
python -m rigorml eda verify .rigorml-runs/eda
python -m rigorml ideas rank "Model demand with promotions" \
  --proposals .rigorml-runs/eda/proposals.json --limit 6 --json
```

Open `.rigorml-runs/eda/report.html`. In this **synthetic** demand example the discount effect changes with traffic. A reference fitted on discovery rows gets about 9.33 RMSE on audit. Adding both marginal bins gets about 9.32. Adding the joint bins and product gets about 3.52. Check *Comparisons* to see whether the product alone could explain the improvement. The simulator makes this interaction deliberately strong.

[![Demand prediction errors on simulated data](../../assets/deep-eda.png)](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-diagnostics.html)

## Choose the split

Declare the deployment unit first. Choose one of these examples and substitute your own fields and a new output directory.

```bash
python -m rigorml eda scan sample.csv runs/independent \
  --task classification --target churn --metric log_loss \
  --split iid --drop row_id --categorical plan_code

python -m rigorml eda scan customers.csv runs/customers \
  --task regression --target cost --metric mae \
  --split group --group account --drop invoice_id

python -m rigorml eda scan orders.csv runs/later \
  --task regression --target demand --metric rmse --split time \
  --time observed_at --series store_id --gap 7 --drop settled_price
```

| Mode | Unit held together | Discovery predictions | Check before use |
|---|---|---|---|
| `iid` | Identical retained input rows | Three disjoint folds | Confirm independent examples. Drop IDs and fields created after the outcome. |
| `group` | Entire entity | Three disjoint folds of entities | Choose the broadest shared source that could leak across folds. |
| `time` | All rows at the same global timestamp | An initial warm-up, then three expanding fits | Use a numeric or ISO clock. Ensure outcomes have matured at every cutoff. |

The default split is approximately 60/20/20 by unit. Unequal groups change the row counts. Time gaps remove the indicated number of **distinct global timestamps** before each evaluation boundary. Seven observed ticks may span minutes or months. For variable forecast horizons, purge overlaps by true label end times upstream. Earlier observable inputs can still supply lag values across a gap. For a strict information blackout, mask those inputs upstream too. A time split allows previously seen entities to recur. Build an external split if you need both new groups and later dates.

The local reader accepts an uncompressed UTF-8 CSV up to 256 MiB with unique headers, 60–150,000 rows, 1–256 candidate fields and at most six million predictor cells. Each split also needs sufficient units and training support. Repeated `--drop` and `--categorical` arguments are allowed. Specify a valid continuous target for regression, or 2–32 classes known in discovery for classification. Use RMSE or MAE for regression and log loss, multiclass Brier or accuracy for classification. Accuracy gains use relative reduction in error rate. Use the official evaluator separately for weighted scores, ranking, utility, structured forecasts and censored outcomes.

## How a choice is made

| Stage | What the engine can see | What gets locked |
|---|---|---|
| Discovery | Features and labels from discovery, three sets of predictions from models that did not fit those rows | A representative for each eligible mechanism, up to five high-loss groups and `search_sha256` |
| Check | Predictions on separate units from models fitted on discovery | Practical gains, uncertainty, one decision, proposals and `selection_sha256` |
| Audit | A final development partition for the fixed decision | Reference and policy scores, direction of subgroup effects and an interval for the attempted change |
| Follow-up | Check rows for component diagnostics | Smaller candidate explanations for a new experiment |

The two digests record the computational sequence. A single-process scan can access its input table. For stronger isolation, keep a separate evaluator and a private final test. The release study [published its decisions before grading](https://github.com/moti4k/RigorML/commit/8ced129).

### Reference and feature search

The reference is ridge regression or logistic regression. Each discovery fold estimates its own preprocessing, including exclusion rules. The check and audit fits share the same discovery training set. Numeric data use median imputation, scaling and clipping. Up to twelve frequent categories get separate indicators. Long free text gets a length proxy. Inspect quarantined constants, probable identifiers and near-deterministic target mappings manually. A legitimate highly predictive field may trigger a warning, and a delayed field can evade every heuristic.

The search examines residual means in discrete cells with small-cell shrinkage. Pair scores discount each individual contribution. At most 64 candidate fields enter the pair search. When there are more, half the slots are reserved for a seeded sample of lower ranked fields. This leaves room for interactions such as XOR. The pipeline tests the following changes.

| Change | Matched comparison |
|---|---|
| Curve | Add training quantile bins and a quadratic term. Inspect each separately and check whether missingness explains the effect. |
| Interaction | Compare joint bins and a numeric product, where defined, against the reference and an additive model with both marginal bins. |
| Missingness | Add one missing-value indicator. Verify that missingness has the same meaning at deployment. |
| Regime | Add intercepts for three clusters fitted on numeric discovery inputs. |
| Lag | Add an earlier input and history availability indicator within each series. Screen up to 16 numeric fields and delays of 1, 2, 4, 8, 16, 32 or 64 observed events. |

For time data the engine averages simultaneous input observations *before* shifting them within each series. It creates no lagged target features. The time diagnostics describe the largest discovery series. They report the strongest frequencies, dyadic autocorrelations, Haar detail energies and the location of the largest cumulative departure when enough ticks exist. Periods count observed events. Check irregular spacing and validate the period on later forecast origins.

### What the statistical checks mean

- The column table includes binned mutual information, Pearson correlation where meaningful, [distance correlation](https://arxiv.org/abs/0803.4101) and a normalized centered alignment inspired by [kernel independence testing](https://papers.nips.cc/paper_files/paper/2007/hash/d5cfead94f5350c12c322b5b664544c1-Abstract.html). These are descriptive estimates. Up to 4,096 discovery rows enter the marginal and residual screens and 160 enter kernel summaries.
- The numeric geometry report includes spectral effective rank, leading variance share and a simplified [two-nearest-neighbor dimension estimate](https://www.nature.com/articles/s41598-017-11873-y) on up to 512 unique points. Unstable estimates are omitted when too many radii tie. Treat these numbers as leads for compression tests.
- [Error slicing](https://research.google/pubs/slice-finder-automated-data-slicing-for-model-validation/) motivates the search for repeatable high-loss regions. A candidate covers at least six observations and 5–70% of screened discovery rows. The reported excess is the mean row loss inside the region minus the mean outside. RMSE uses **squared** row errors here. Support below four per side leaves the contrast undefined. Repetition means the sign persisted. Overlapping regions can share the same mistakes.
- With independent singleton units in the check partition, at most 1,536 rows enter the permutation tests. The default 499 shuffles use a [plus-one correction](https://arxiv.org/abs/1603.05766) and [Holm adjustment](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf) over the frozen feature associations and loss contrasts together. Grouped, temporal and repeated check units have no row permutation p-values. Repeated searches require a fresh confirmatory design.
- Association tests ask whether a feature and target are dependent, or whether a slice has excess loss. **Only a paired predictive comparison can qualify a change.** A useful main effect can give an interaction a low p-value even when the additive model is equally good.

### Set the policy before looking

Both policies require more than the chosen relative gain on check (`--margin 0.005` by default), including the additive comparison for interactions. Pick the best eligible check score. If none qualify, retain the original. The recorded `audit.attempt` can then be a rejected comparison. Report `audit.policy` for the actual decision.

| Option | Selection | Suitable use |
|---|---|---|
| `--policy guarded`, default | Also require a positive paired bootstrap lower percentile for every required contrast. Undefined bounds block changes. | A conservative first pass |
| `--policy explore` | Keep the same margin and display the uncertainty without requiring a positive lower bound. | Finding candidates for an independent confirmation |

The screen uses 1,000 paired resamples and the lower percentile at 0.05 divided by the number of predictive contrasts. It is a heuristic. The audit interval is a separate 95% percentile interval for **absolute** improvement, conditional on the fitted models. Paired resampling uses whole units or circular timestamp blocks of approximately the cube root of the number of ticks. Check block length sensitivity before making decisions about persistent signals. Null bounds can indicate too little information.

## Bring your model

Export the layout on the exact development file you will analyze. The included [small regression example](../../examples/eda/forecast.py) fits a fresh imputer and an Extra Trees model on each permitted training mask.

```bash
mkdir -p runs
python -c 'from ml_system.eda import demonstration; demonstration()[0].to_csv("runs/development.csv", index=False, mode="x")'
python -m rigorml eda layout runs/development.csv runs/plan.csv \
  --target demand --task regression --split iid
python examples/eda/forecast.py runs/development.csv runs/plan.csv runs/pred.csv \
  --target demand --features traffic temperature discount stock
python -m rigorml eda scan runs/development.csv runs/external \
  --target demand --task regression --split iid --predictions runs/pred.csv
```

1. Keep input order and use `position` as the zero-based CSV row number. Use `fit_0`, `fit_1` and `fit_2` to train the three discovery predictors on rows marked 1. Predict rows with matching `fold`.
2. Use `fit_check` and `fit_audit` for the corresponding `phase`. Both use discovery rows. A warm-up row may be available for fitting and require no prediction. Never train on tokens or layout metadata.
3. Return exactly one row for every token whose phase differs from `unused`. For regression the header is `token,prediction`. Classification uses `token,p0,p1,…` in sorted discovery label order. Provide all probabilities, finite and summing to one. Tokens bind to the parsed input, order and layout. The tool can verify alignment. The training code remains responsible for honoring the masks.
4. Supplied predictions enable diagnostics only. Refit an actual challenger against the same external pipeline on fresh data before claiming a repair.

## Keep the evidence

Each run needs a new directory. The CLI outputs a receipt. Store it separately, then run `python -m rigorml eda verify DIRECTORY --expect RECEIPT`. Without a trusted original digest, verification checks local consistency only.

| File | Purpose |
|---|---|
| `report.html` | Offline viewer with searchable fields, error groups, ablations and next tests. Open locally after download. |
| `report.json` | Machine-readable stages, scores, coverage, hashes and uncertainty. |
| `proposals.json` | Check-stage hypotheses accepted by [the idea queue](IDEAS.md). Keep your independent solution sealed before reading suggestions. |
| `manifest.json` | Hashes of the generated outputs. |
| `members.csv` | Optional `--members` output with positions, folds and frozen group memberships. Keep private. |

Column names, aggregate diagnostics and tokens can be sensitive. Review generated text as data before feeding it to an agent. The report never needs a cloud service. The command records development evidence and trains diagnostic models in memory. It does not save a deployable estimator or promote an idea to global memory.

## What changed on 62 datasets

[Download the interactive study](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-feature-selection.html) · [Frozen protocol](deep15/protocol.json) · [Decisions](deep15/freeze.json) · [Raw scores](deep15/grade.json) · [Per-task changes](deep15/summary.json)

We reused 54 classification and eight regression datasets from earlier RigorML studies. The [pinned PMLB snapshot](https://github.com/EpistasisLab/pmlb/tree/7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68) was verified by archive digest. Each table contributed up to 2,400 rows and two splits. The script masked audit targets after validating class support, froze decisions for all 124 splits, and graded them in a separate invocation. All 62 datasets were eligible.

For each split we computed `100 × (1 − policy loss / fixed loss)`, using log loss or RMSE. We averaged the two seeds within each dataset, then averaged across datasets. Each tie is an equal measured result. The random comparison gets the same number of check candidates per feature family and the same guard, including the additive comparison. It reuses the fitted clustering.

| Choice | Mean reduction | Median | Better | Tied | Worse | Worst increase | Changed splits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random representative | 2.91% | 0.00% | 19 | 42 | 1 | 0.23% | 28/124 |
| Guarded (`screened`) | 6.54% | 0.00% | 25 | 35 | 2 | 2.66% | 45/124 |
| Explore (`unchecked`) | 9.68% | 3.51% | 48 | 3 | 11 | 11.50% | 100/124 |

The predeclared guarded comparison averaged **+6.54%** against the fixed reference with a 95% paired bootstrap interval of **+3.50% to +10.12%** across datasets. Compared with random feature selection, the extra gain was **3.63 percentage points** [1.58, 6.12]. Compared with the margin-only rule it was **−3.14 points** [−4.80, −1.59]. We used 20,000 draws. Related datasets may violate independence.

The default retained its reference on many splits. Large gains on `mushroom` and `nursery` influenced the mean. It lost on `tokyo1` and `529_pollen`. The largest explore loss was on `wine_recognition`. These are development results against fixed linear models on familiar public tables. They establish neither a comparison between coding agents nor expected gains on new domains, live markets or private leaderboards.

### Known-answer checks

[140 generated datasets](deep15/controls.json) · [Generation code](deep15_controls.py)

Each case uses 20 seeds, 1,200 rows per seed and 199 permutations where applicable. These are engineering checks on deliberately strong signals.

| Generator | Guarded changes | Explore changes | Observation |
|---|---:|---:|---|
| Pure noise | 1 | 3 | All four decisions across policies that changed the reference made it worse. No adjusted association or subgroup check passed. |
| Linear response | 1 | 3 | Association was visible on all 20 seeds. The linear model already captured the main effect. |
| Noise shared by entity | 0 | 1 | The entity-aware split kept related rows together. |
| Quadratic | 20 | 20 | Both selected the planted field. |
| Noisy XOR | 20 | 20 | Both selected the planted pair. |
| Missing-value signal | 20 | 20 | Each chose the indicator ten times and a curve on the same field ten times. |
| Four-event lag | 20 | 20 | Both recovered the correct field and lag with a three-tick gap. |

The missing-value case illustrates a misleading attribution. On the ten guarded runs that selected a curve, bins alone reduced check RMSE by 63.95% on average, the missingness flag by 63.88%, and the quadratic term by 4.94%. The bins already included a missing category. Component checks explain an existing decision on reused data. Validate the simpler feature on new units.

## Reproduce

From the repository root, recompute the frozen summary without downloading data. Use a fresh directory for each replay. The code creates new outputs exclusively and refuses to replace an earlier run.

```bash
mkdir -p .rigorml-runs/replay
cp benchmarks/system/deep15/{freeze,grade}.json .rigorml-runs/replay/
python -m benchmarks.system.deep15_run summary --out .rigorml-runs/replay
diff -u benchmarks/system/deep15/summary.json .rigorml-runs/replay/summary.json
python -m benchmarks.release.deep_eda .rigorml-runs/study.html
python -m unittest benchmarks.system.tests.test_deep_eda
```

A full replay downloads the public archives if missing and checks every SHA-256. Inspect the dataset terms for your use. Raw tables are excluded from the release. The recorded run used Linux, Python 3.11.15, NumPy 2.2.6, pandas 2.3.3, SciPy 1.16.3 and scikit-learn 1.7.2. The release tests also exercise Python 3.12. Numerical, parser or dependency changes can alter fitted coefficients and hash values.

```bash
out=.rigorml-runs/refit
raw=.rigorml-runs/pmlb
python -m benchmarks.system.deep15_run freeze --out "$out" --raw "$raw" --workers 2
python -m benchmarks.system.deep15_run grade --out "$out" --raw "$raw" --workers 2
python -m benchmarks.system.deep15_run summary --out "$out"
python -m benchmarks.system.deep15_controls "$out/controls.json" --workers 2
```
