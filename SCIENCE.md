# Scientific checks for an ML project

[Learn a projection from training errors](benchmarks/system/auto/directions/README.md) and check it against equally sized random and blended controls. [Find alternatives](benchmarks/system/auto/frontier/README.md) when a mathematical assumption fails.

A useful mathematical claim can change the next experiment. Write down what the outcome measures, what is observable at that time, what transformation the answer should survive and where it could fail. A native solver can propose any alternative. A symbolic equality, a sample association and a better model each answer a different question.

[Time series checks](SOURCES.md#measure-a-source) cover lag asymmetry, spectral coherence and synchronized block resampling. [Inspect a seasonal transfer](benchmarks/system/auto/acquisition/README.md) with separate tests of level, deviation and scale.

[Check whether a temporal pattern improves the next forecast](TIMECHECK.md). Separate short and seasonal history, nonlinear magnitude effects, directional changes, phase, trailing wavelets and optional cointegration. Test the value of the input before crediting its filter.

## Does a forecast change the decision?

[Compare paired out-of-sample losses](benchmarks/system/auto/forecast_value/README.md) across calendar dates, decompose binary loss by decision thresholds and test a predicted change of sign under a known symmetry. A gain relative to the average of two views can still lose against the original. Evaluate both. [Align delayed inputs and replay a two-model blend](benchmarks/system/auto/forecast_value/README.md#align-a-slow-and-a-fast-source) against fixed controls using only previously reported outcomes.

## Are two proposed features the same?

```bash
python -m rigorml auto identity examples/auto/translation.json translation-result.json
python -m rigorml auto identity examples/auto/gain.json gain-result.json
```

Supply `left` and `right` as polynomials with optional `left_den` and `right_den`. For example, `{"left":"(x-y)**2","right":"(x+t-y-t)**2"}` checks invariance to a common offset. A changed denominator can break it. The checker expands the cross-products with exact rational coefficients. If their difference is nonzero it constructs a counterexample and recomputes both values exactly.

- The claim holds over real arguments where both denominators are nonzero. A canceled factor may still exclude a point. Strictly positive integer witnesses may lie outside physical support. Check units, ranges, rounding, overflow and the actual implementation separately.
- The grammar admits names, integer constants, unary minus, addition, subtraction, multiplication, division by a nonzero constant and powers 0–12. Put variable denominators in their own fields. Each expression is bounded to 400 characters. Expansion has limits on degree, terms and work. No code runs from the claim.
- To see why the witness search terminates, hold all variables but one symbolic. A nonzero polynomial has a nonzero coefficient polynomial in the selected variable. At most its degree many substitutions can kill it identically. Avoid the union of forbidden values for the difference and the two denominators. Repeat until every variable has a value. A failed bound or parsing error leaves the claim unresolved.
- For a broader proof use a theorem prover with the correct statement and an independently checked proof artifact. This small normalizer has no Lean dependency or kernel certification.

## Does extra information improve an actual decision?

Reserve the true deployment test outside the development table. Use the repository environment for numerical work.

```bash
python examples/arena/make.py sample
python -m rigorml auto math sample/train.csv examples/arena/card.json sample/probe.json
```

The input accepts a [Deep EDA contract](benchmarks/system/DEEP-EDA.md) at the root or in `contract`. Match the user's metric and split. Only the contract is consumed. The built-in reference uses ridge or logistic regression regardless of other card fields. Export a stronger control when possible.

```bash
python -m rigorml auto math DEV.csv CARD.json layout.csv --layout
python -m rigorml auto math DEV.csv CARD.json report.json --forecasts own.csv
```

For the optional external control supply `token,prediction` or `token,p0,p1,…` in sorted class order for exactly the search out-of-fold and check rows. Train fold `j` only on `fit_j`, and fit check forecasts only on `fit_check`. The layout includes row positions and split masks. Tokens for all other phases are blank. Verify code provenance and data access separately. Alignment cannot certify how the forecasts were trained.

The design keeps duplicate predictor rows together for IID splits, whole groups for grouped splits and strictly earlier training clocks with a configurable gap for time. It assigns approximately 60/20/20 percent of units to search, check and internal audit. Layout validation and hashing see the input table. The probe never uses audit labels to learn, rank, adjust or score. Do not send secret test labels to it.

1. Estimate out-of-fold residuals on search. Fit encodings on search. Rank individual cells and a joint cell by regularized residual energy. Include up to eight additional columns sampled beyond the top eight to retain weak marginals. The pair pays a penalty equal to the stronger individual screen. Report the two hypotheses separately.
2. On check, estimate information in the proposed feature beyond a coarse reference forecast. Use empirical `I(X;Y|Z) = I((X,Z);Y) − I(Z;Y)` in nats. For classification, Z represents predicted class and confidence above the search median. For regression, use search quartiles of forecasts and targets. Sparse tables inflate plug-in estimates. Information beyond a binned forecast need not add anything to a continuous forecast.
3. For each cell add the sum of its search residuals divided by its count plus 20. Unseen cells retain the original prediction. For classes, clip adjusted entries to [0.0001, 1] and normalize. Compare losses on the same check units. Positive relative gain means lower loss, including error rate for accuracy.
4. Only for declared IID data with unique checking units, shuffle target codes within forecast strata on at most 2,048 check rows. Count ties and include the observed arrangement in the Monte Carlo p-value. Separately test whether more than half of non-tied check rows improve, using a one-sided binomial sign test. Apply Holm at 0.05 over both tests for every shortlisted proposal, retaining untestable slots. For groups, time and repeats give descriptive evidence only. Neither test establishes a positive change in **mean** risk. Repeated looks across studies require a separate confirmation plan.

`replicate` calls for new data when both screens and the relative margin pass. `association_only` flags evidence of association without the full predictive check. `unconfirmed_gain` flags a promising metric only. `retain_control` keeps the incumbent. These labels help design a follow-up. They never substitute for the original grader. See [the 16-task replay](benchmarks/system/auto/MATH.md).

## Translate the same question to a different domain

| Proposal | Counterexample to seek | Native measurement |
| --- | --- | --- |
| Images are rotation invariant | Direction changes the label or the crop loses information | Hold out subjects. Measure per-angle errors against training without augmentation. |
| A forecast needs a state variable | Reception delay removes the apparent lead | Purged rolling origins and missing observations. Compare with seasonal and persistence controls. |
| A physical relation is identifiable | Different parameters produce identical trajectories | Check units, singular values, perturbations and transfer to an unseen regime. |
| A retrieval reranker helps | The correct item is absent from the candidate pool | Freeze queries and candidates. Separate recall from reranking gain and latency. |
| A generator is correct | A formally valid output violates the user's actual specification | Keep the task grader, adversarial cases and resource budget fixed. |
| A price signal is useful | The signal vanishes after latency or occurs only at unfillable quotes | Replay available quotes, order events and costs offline. Compare with no action and report missing fills. |

## Why these tools

There is no common scoreboard for workbenches, theorem provers and ML agents. The sources below informed particular choices. RigorML does not require subscriptions to those systems or claim their results.

| Reference | What transfers | What to verify |
| --- | --- | --- |
| [OpenScience workbench](https://www.openscience.sh/docs) and the [separate local OpenScience project](https://open-science.dev/) | Connect a question to runs, evidence and review. Keep an inspectable history across sessions. | [Project plan](PROGRESS.md) tracks digests. A file hash certifies neither experimental design nor the truth of a claim. |
| [OpenAI on skills for GPT-6 Astra](https://developers.openai.com/blog/rethinking-skills-and-prompts-for-gpt-6-astra), [Codex Goals](https://developers.openai.com/cookbook/examples/codex/using_goals_in_codex) and [Anthropic on long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) | Give the agent a short brief and a verifiable end state. Keep optional workflows out of the default prompt. | [Direct session pilot](benchmarks/system/auto/forward/README.md). Small differences require fresh repetitions. |
| [Co-Scientist](https://arxiv.org/abs/2502.18864), [AI Scientist-v2](https://github.com/SakanaAI/AI-Scientist-v2) and [AlphaEvolve](https://arxiv.org/abs/2506.13131) | Generate alternatives, preserve a candidate history, test mutations and rank verified outcomes. | A reviewer's preference is a source of hypotheses. Re-evaluate the promising branch on protected examples. |
| [Hyperband](https://www.jmlr.org/papers/v18/16-558.html) and [autoresearch](https://github.com/karpathy/autoresearch) | Match budgets and make the evaluation cheap enough to repeat. | Our scheduler rotates through ready areas with one extra evidence-backed turn. It does not implement Hyperband or assume early performance ranks final fits. |
| [SciML](https://docs.sciml.ai/DataDrivenDiffEq/stable/), [PySR](https://arxiv.org/abs/2305.01582) and [SINDy](https://arxiv.org/abs/1509.03580) | Represent a hypothesis in a suitable basis. Look for an equivalent simpler formula before training. | Our algebra command checks supplied identities. It cannot infer units or find arbitrary differential equations. |
| [Lean's ring tactic](https://leanprover-community.github.io/mathlib4_docs/Mathlib/Tactic/Ring/Basic.html), [LeanDojo](https://arxiv.org/abs/2306.15626), [Goedel-Prover-V2](https://arxiv.org/abs/2508.03613) | Separate proposals from the checker. Use explicit error feedback, legal premises and a normal form. | Require checked statements for formal claims. Try constructing a [counterexample](https://openai.com/index/model-disproves-discrete-geometry-conjecture/) before increasing proof search. |
| [First Proof](https://openai.com/index/first-proof-submissions/), [HypoBench](https://arxiv.org/abs/2504.11524), [ScienceAgentBench](https://arxiv.org/abs/2410.05080) and [MLE-bench](https://github.com/openai/mle-bench) | Separate novelty, execution and validation. Evaluate the exact task against a held outcome. | Keep training diagnostics, public examples, formal results and independent reproductions distinct. |
| [Testing Conditional Independence](https://arxiv.org/abs/1711.11560), [Phipson and Smyth](https://arxiv.org/abs/1603.05766) and [Holm](https://www.jstor.org/stable/4615733) | Treat conditioning, permutation resolution and multiplicity as parts of the experiment. | Within-bin permutations assume exchangeability under the discrete null. Our test is not the sample-optimal algorithm in the first paper. |

For primary sources with page locators, use `python -m rigorml papers TOPIC`. The new pairs are `symbolic`, `formal`, `conditional`, `scientific-evaluation`, `research-controls` and `hypothesis-search`. [How to verify the PDFs](benchmarks/system/PAPERS.md).

## When one observation decides the result

Run `python -m rigorml compare --help` with aligned data. The `sensitivity` section reports the largest share of loss held by one evaluation unit, the range of paired gains after removing each unit in turn, and the number of strict reversals. It removes an entire group when a unit column is supplied. For RMSE, shares use squared error and every new score takes a fresh global root. Accuracy uses error counts. Removing observations is a diagnostic only. Keep the official population for the actual score.

## How often does an interval miss the busiest periods?

For a numerical forecast, first save point predictions made without access to later outcomes. Use a JSON list of rows `[batch, observed, predicted]`. Batches run from zero in consecutive order. A batch groups all predictions made before its labels arrive. Use a consistent unit such as a day. Keep missing readings out of the list and document exclusions. A completely missing batch requires a separate clock policy. The command cannot detect leakage in supplied predictions.

```bash
python -m rigorml auto bands rows.json audit.json --start 56 --window 28 --block 7 --delay 1 --condition
```

The check starts on batch 56. A delay of one makes outcomes from batch 55 available. At delay two the last available batch is 54. The fixed interval uses all initially released errors. Each rolling interval uses the last 28 released batches. Each reference needs nine observations or more. The check needs at least two blocks. Use many more for meaningful uncertainty estimates.

Inspect `check.all` alongside `check.high` and `check.rest`. High forecasts exceed the initial 90th percentile. A missing slice appears as null. The extreme error threshold is also fixed on initial data. Within-group and between-group components add up to population residual variance. With `--condition`, estimate separate widths for the two groups, reverting to pooled widths below 40 available observations in a group. The optional contrast measures conditioning against rolling. The primary contrast measures rolling against fixed. Positive gain favors the change. Inspect widths, coverage and score together. Full details are in the [two-city study](benchmarks/system/auto/bands/README.md).
