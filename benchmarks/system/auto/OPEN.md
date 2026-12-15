# How much freedom should the selector have?

[Run your own comparison](../../../OPEN.md) · [First panel](discovery.json) · [Transfer splits](transfer.json) · [Input hashes](pmlb.json)

**The conservative selector discarded useful candidates. Relaxing it also caused regressions.** We compared selection rules on the same seven forecasts per split. This tests a specific mechanism within RigorML. It cannot rank coding agents.

## Transfer across 16 datasets

We used [PMLB](https://github.com/EpistasisLab/pmlb/tree/7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68) with twelve classification and four regression datasets. We fixed the candidates, three splits per dataset and all six policies before grading any of the 48 splits. The lock begins `c31cf719fc9e`. Within each dataset we averaged three audit scores, then counted one result per dataset. Ties use absolute difference at most 1e-10. Lower is better for both log loss and RMSE. The median is taken over task-relative loss reductions, including ties.

| Candidate | Reference | Wins | Ties | Losses | Median reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| Best qualifying check score | Conservative rule | 10 | 4 | 2 | 2.78% |
| Same direct choice with kernel | Direct choice without kernel | 5 | 8 | 3 | 0.00% |
| Resampled mixture | Best qualifying check score | 12 | 3 | 1 | 2.49% |
| Resampled mixture | Conservative rule | 11 | 3 | 2 | 6.78% |
| Resampled mixture | Equal weights | 12 | 0 | 4 | 8.93% |

In `new_thyroid` the resampled mixture **increased** log loss by 26.67% relative to conservative selection. It also lost on `ionosphere`. Conversely, on `230_machine_cpu` it reduced RMSE by 34.29% against that rule. The direct selector picked the external model on 18 of 48 splits. Extra choice helped in some settings. The margin, calibration and sample size matter. The production default remains unchanged. Studio study 07 shows all tasks, including losses.

**What was held constant.** We used the same deterministic, near 60/20/20 layout by distinct feature vectors. All transforms used fit rows. Every candidate predicted the same checking and audit units. Local models were refit before grading and a changed prediction failed verification. The supplied kernel script and predictions were hashed. We used RBF kernel ridge for regression and a three-fold calibrated SVC for classification. The direct rule replaces boosting only for a relative loss reduction above 0.5%. Guarded selection also requires a positive adjusted lower bound. The mixture uses 512 resamples of the checking units, sharing votes between tied winners. The [ensemble literature](https://proceedings.mlr.press/v32/lacoste14.html) motivates uncertainty-aware weights. Our implementation uses empirical winner frequencies. It is not a posterior guarantee.

**Limits.** Small convenience sample, one archive, no agent calls, simulated independent rows and repeated splits of the same observations. Schema checks included duplicate and target-correlation inspection. We removed the index in `prnn_crabs` and observation, hospital and date identifiers in `biomed`. The holdout may still contain related samples. No claim of prospective deployment or clinical usefulness follows. Numerical columns may include codes. Screening and choosing multiple policies both risk [selection bias](https://jmlr.org/papers/v11/cawley10a.html). Test the preferred policy prospectively on a different population with serving costs included. Do not mix task metrics into one raw average.

## What did discovery find?

Before the PMLB transfer we ran five packaged datasets and four designed fixtures, each with a single split and three policies. See [the recorded decisions](discovery.json). The direct choice improved on four of the five packaged tasks and tied on one. Adding the external model to the conservative selector changed none of nine decisions. A separate [seven-route smoke test](README.md) used different splits and starters. Scores across these studies are not paired.

Two observations motivate the formulas. [AI Feynman](https://arxiv.org/abs/1905.11481) uses structure such as symmetries to reduce symbolic search. [Carandini and Heeger](https://pmc.ncbi.nlm.nih.gov/articles/PMC3273486/) describe divisive normalization of responses. We use these as possible input transformations. For a fit-standardized pair `a, b`, form a numerator from `ab`, `(a−b)²` or `a²+b²`, then test gain `1/(1+a²+b²)` or `1/(1+mean(z²))`. The latter uses all standardized inputs of one sample. We skip the algebraically redundant energy/local combination. A diagnostic ranks formulas by alignment with fit residuals. The spectrum and effective rank are fit diagnostics, not significance tests.

The six local fits are linear, boosting, linear plus numerator, linear plus gain, linear plus the two separate terms, and the same model with their product. Only the last contrast isolates that product. For the designed saturation case, the search recovered `ab/(1+a²+b²)` on the correct two variables. RMSE fell from 0.09477 with separate terms to 0.02705 with the product. On the independent noise case, the product increased error from 1.00584 to 1.00897. Across the two panels, grouping by dataset and formula family gave **16 lower and 16 higher** descriptive errors. A family can contribute more than once if different splits generate different compositions. These are exploratory observations with varying operands. A generated formula is not a claim of scientific novelty.

## Research design sources

| Reference | What we adopted | What still needs a test |
| --- | --- | --- |
| [OpenAI harness engineering](https://openai.com/index/harness-engineering/) and [Anthropic on long tasks](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) | Short entry points, resumable checklists and verifiable handoffs | Effects on completed ML tasks over many sessions |
| [ML-Master 2.0](https://arxiv.org/abs/2601.10402) and [MARS](https://arxiv.org/abs/2602.02660) | Separate per-run records from transferable observations. Preserve alternatives and their costs. | Whether historical priors beat an unaided solver across families |
| [AIDE](https://github.com/WecoAI/aideml) and [MLEvolve](https://github.com/InternScience/MLEvolve) | Keep independently authored predictors available alongside generated variants | Branch scheduling and exploration at equal wall time |
| [TabArena](https://arxiv.org/abs/2506.16791) | Report fixed models and ensembles separately, retain adverse cases | A broader timed comparison with maintained baselines |
| [MLE-bench](https://github.com/openai/mle-bench) | Distinguish an official grader and an agent run from archived local choices | Actual matched, isolated runs with grader reports |

## Reproduce

From the repository root in the core environment, set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`. Use fresh directories. Preserve the final line from each freeze command and substitute that hash in the next command. Runtime measurements will change receipts.

```bash
python -m benchmarks.system.auto.discovery freeze .rigorml-runs/pilot
python -m benchmarks.system.auto.discovery grade .rigorml-runs/pilot --expect PILOT_HASH --output .rigorml-runs/pilot.json
python -m benchmarks.system.auto.transfer fetch .rigorml-runs/sources
python -m benchmarks.system.auto.transfer freeze .rigorml-runs/transfer --data .rigorml-runs/sources
python -m benchmarks.system.auto.transfer grade .rigorml-runs/transfer --expect TRANSFER_HASH --output .rigorml-runs/transfer.json
```

Only `fetch` uses the network. Check rights for your intended use before downloading. You can instead provide the sixteen original `.tsv.gz` files in the sources directory. The script pins one upstream revision and checks SHA-256 before reading each file. No training rows or raw predictions are included in this repository.
