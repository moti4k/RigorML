# Let the task determine the experiment

A useful handoff gives the solver a decision, a constraint and a way to discover a mistake. Keep outside solutions out of the first attempt when independence matters. Use a short brief for the solver and keep the full research ledger for later challenges.

```bash
python -m rigorml auto brief "Predict failures on a previously unseen line" \
  --purpose production --domain vision --metric "recall at 1% false alarms" \
  --mode blind --native --focus --budget-minutes 90
```

The brief above carries a 90-minute active budget. It creates no project files, starts no training and needs no previous experiments. A brief alone does not enforce a time limit. Finish earlier if the result already meets the user's needs. Keep enough time to check and deliver the result.

For a known failure, supply your own test and the earliest meaningful observation. Add `--track NEW_FOLDER --head-file NEW_FILE --budget-minutes 2880` to the next example to persist a two-day project if those minutes have been authorized. The tracker records time. Use [allocation](ALLOCATION.md#protect-the-first-meaningful-result) for actual stage estimates and a wall-clock deadline.

```bash
python -m rigorml auto brief "Forecast outages after restarts" \
  --purpose research --domain series --mode offline --focus \
  --probe "Stop and resume the same predictor around observed restarts. Compare with continuous state." \
  --minimum "Include a full recovery window on held machines. Report failures per machine."
```

When data are missing, specify `--data missing`. The output surfaces the gap and defers the probe. For a narrow repair, reproduce it directly. For a substantial new study, use the [research workflow](RESEARCH.md) to investigate evidence and alternatives in a separate context. Carry back the few observations that could change the next experiment.

## Check what changes the winner

With no flags, `auto brief` suggests a domain, purpose and data state from the request. Inspect `intake` for competing signals. Explicit options override the suggestions. A reference to a file does not establish access to training labels. Inspect project evidence before fitting. With unknown data, a focused brief points to input inspection or preserves the user's own proposed test with a separate input check.

Start with a frozen control. Use **development data only**. Trace timestamps and fitted transforms in the [training boundary](CONTINUE.md#check-the-training-boundary). Then choose checks that can change the next experiment.

```bash
python -m rigorml auto support dev.csv --target y --group site --features size temperature speed
python -m rigorml auto pair-scan iid_fit.csv --target y --features size temperature speed --iid
```

- **Repeated groups.** Use `support` for small finite numeric regression panels with at least four entities. Expect 24 tree ensembles plus linear fits over two four-fold schemes. Compare the pooled RMSE, worst held group, shared entities, distant feature slice, and frequency of a change in leader. If scores disagree, use the future unit to design confirmation. For known groups in a future period, build a chronological evaluation with observed label delays. Neither built-in scheme enforces time.
- **Hidden products.** Use `pair-scan` only when the labels are exchangeable under the global independence null. Select a finite numeric panel before inspection. The tool repeats the best-pair search on every permutation. Repeated searches over panels need a separate correction. High correlation can be explained by main effects or proxies. Confirm by adding only the selected product to the same control on new units. Keep the product centering fixed from fit rows. For time series or clustered observations, derive an appropriate block or model-based null instead.
- **An unsuccessful correction.** On squared loss, [separate direction and magnitude](benchmarks/system/auto/intake/README.md#is-a-candidate-wrong-or-just-too-strong) with matched predictions. Learn any shrinkage factor inside development. Keep the original solution until the change survives confirmation.
- **Conflicting evidence.** Record what would reverse the choice. Query a public mechanism, a competing failure explanation and an analogous field when permitted. Open the source methods and executable changes. Count shared datasets once. Preserve useful negative transfers, actual cost and which decision changed. Offline and blind runs retain their own boundaries.

[Reproduce the request audit, group experiments and noise controls](benchmarks/system/auto/intake/README.md).

## What counts as a new solution?

1. **Independently proposed.** Record the failure, a suspected cause and the predicted effect before reading similar solutions. State which data and code were already seen. An independent derivation may rediscover existing work.
2. **Different behavior.** Identify the closest simpler implementation. Construct an input, regime or change of scale on which they predict different outcomes. Test that difference and a control that should erase it. A new string, new architecture name or different weight initialization is weak evidence.
3. **Useful.** Charge the search and compare the selected solution with a strong baseline, a same-input ablation and a strong fixed alternative. Freeze decisions before a fresh test. Report failed regimes. Replicate on another family or time period before updating a general policy.
4. **Scientific priority.** Search by equation, assumptions, limiting cases and operations across fields. Read implementations and precedents. Record the closest match, the remaining distinction and the scope of the search. These tools do not certify a world first.

An arbitrary new algorithm can go through the project's own evaluator or [the forecast exchange](OPEN.md#how-to-use-original-work). A signal that depends on a new measurement, model state or loss can justify changing the entire training program. Ask the solver for an executable alternative outside the catalog when the baseline and its revisions make the same mistakes. Preserve a free attempt without retrieval hints.

## Try a search with a separate evaluator

The [offline example](examples/auto/synthesis_demo.py) compares a tree model, a linear correction, a generated expression and an independently coded symmetry operation outside the search language. It repeats every fit, checks files and lets the existing evaluator select before it opens test labels. It uses a known simulation to test the plumbing. Its scores say nothing about external tasks.

```bash
r=$(mktemp -d)/demo
python examples/auto/measurement.py "$r"
python -m examples.auto.synthesis_demo "$r"
```

### Use your own regression signals

```bash
python -m rigorml auto synthesize correction.csv query.csv new-proposals --rounds 3 --width 4
```

- Supply a unique `token`, a frozen `base` prediction and one to sixteen finite numeric signals in a consistent order. Only correction rows have `target`. Treat each column as a signal, so remove identifiers, timestamps used only for splitting and any unavailable information. Choose signals based on the task. A hard-coded formula library cannot infer their meaning.
- Train the base on separate units. Use different rows for fitting corrections, selecting a proposal and the final test. Respect whole groups or temporal order and outcome delays. Tokens detect direct identity reuse only. The caller must enforce every other boundary.
- The output has `models.json` with expressions, coefficients, clipping, input and code digests, and `predictions.csv` with the base, linear ablation and a candidate per depth. Treat this as a set of proposals. Match an untouched validation set by token to choose among them. Never pick depth using final outcomes.
- The search standardizes and clips each signal to ±6 on the correction set. It combines terms by product, absolute difference, division by one plus a square, and sum divided by one plus absolute difference. Each intermediate result is clipped to ±8. At each round, extend retained expressions with one input. Rounds range from one to five and width from one to twelve.
- Project each expression off the intercept and linear signal span using a truncated pseudoinverse. Skip near-zero directions and duplicate normalized directions on those rows. Pick the strongest absolute inner product with the remaining error, retaining the best so far. Add its fitted coefficient to the linear correction and cap the total correction at twice the root mean squared base error. A printed term describes only the nonlinear part before projection. These checks do not prove symbolic uniqueness.
- This is a bounded regression experiment. It can miss interactions with weak intermediate terms and overfit small slices. It does not learn a new loss, invent arbitrary primitives or run a language model. Keep classification probabilities, action policies and structured outputs in an appropriate native evaluator.

[Six public tasks](benchmarks/system/auto/synthesis/README.md) show how validation can choose different answers. Related approaches include [symbolic regression with PySR](https://arxiv.org/abs/2305.01582), [algorithm evolution in AutoML-Zero](https://proceedings.mlr.press/v119/real20a.html) and [program search with an evaluator in AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/). This small search is an independent implementation. It has not been compared head-to-head with those systems.

[Transfer to forecasting](benchmarks/system/auto/synthesis/temporal/README.md) tests a formula inspired by a materials task. With delayed outcomes, a correction beat its linear control on average while losing to a simple average on most series. Preserve a low-complexity alternative. Recheck which labels were available at model selection as well as fitting.

## Follow a hypothesis into the next window

Use this optional experiment for **one-step numeric forecasts with immediate feedback**. It answers a narrow question. Does the direction of a previous error become more informative when experts disagree in a particular way? For a delayed target, a different loss, an irregular clock or a different hypothesis, design your own availability-aware experiment instead. Do not mix multiple series in a file.

Prepare two chronological CSVs with the same header. Use a consecutive integer tick, the eventual numeric target and at least two finite forecasts issued before seeing that target. Keep a tick with a blank target if no feedback ever arrived. The reader cannot detect leaked forecast inputs. Exclude all other columns.

```csv
tick,target,seasonal,linear,tree
101,31,34,32,28
102,,30,29,30
103,32,31,28,30
```

In this example, `past.csv` contains 120 daily rows. Fit on the first 90, including seven for warmup. Search on the remaining 30. Only open `later.csv` after recording the printed receipt separately. Adjust both the fit boundary and the period to the observation process. Keep at least 24 observed fit errors after warmup and five observed errors for selection. Those are numerical minima, with no assurance of useful statistical power.

```bash
python -m rigorml auto interact propose past.csv plan.json --period 7 --fit-end 90
python -m rigorml auto interact review past.csv later.csv plan.json review.json --expect PLAN_SHA256
```

1. **Propose.** The default search tests 30 combinations from [11 principles](benchmarks/system/auto/interactions/README.md#from-analogies-to-operations). Specify `--pair season novelty` to test a single idea. A choice is recorded even when every alternative loses. The ticket also locks a simple competitor and possible adjustments. All outputs are created exclusively.
2. **Review.** Each prediction can use previous feedback, including earlier realized outcomes in this second window. The proposed change h improves squared error exactly when h(2e − h) is positive, where e is the signed error of the additive model. Inspect the event trace for reversals, overshooting and a few disproportionately influential events. A descriptive win here is insufficient for deployment. Keep the files private. The event trace can reveal original outcomes.
3. **Revise.** Put all prior rows including the reviewed window in `extended.csv`. For example, with 30 reviewed rows this file now has 150 rows. Lock a reason, a second pair and another window. Keep the original and new receipts. Reusing an earlier window for a linked review or changing its prefix is rejected. This is a local integrity check. An external evaluator is still needed for a blinded claim.

```bash
python -m rigorml auto interact propose extended.csv next.json --period 7 --fit-end 120 \
  --pair season spread --after review.json --after-receipt REVIEW_SHA256 \
  --reason "Test whether current dispersion can replace proximity to recent patterns."
python -m rigorml auto interact review extended.csv fresh.csv next.json fresh-review.json --expect NEXT_SHA256
```

For a mechanism outside this vocabulary, pass your own decision-time vectors to [signals](ml_system/auto/interactions.py) as `directions={"innovation": values}` or `states={"backlog": values}`. Use `panel` or `search` on those signals with targets trimmed by the warmup period. Python indices are relative to the trimmed series. Archive the custom code separately or use the [open evaluation path](OPEN.md). The CSV command uses only the built-in operators. Review the [two failed transfer checks](benchmarks/system/auto/interactions/README.md) before borrowing their ideas.

## Check for indistinguishable splits

Do alternative feature cuts partition every training example identically but separate new entities? Check numeric midpoint splits on **development** inputs, then test the actual trainer. Use only inputs allowed for the experiment.

```bash
python -m rigorml auto split-twins fit.csv dev.csv --features size height age
python -m rigorml auto split-twins fit.csv dev.csv --features size height age --stress-target y
```

The first command requires no labels. It checks pairs of columns in both directions. Each side must contain at least 5% of fit rows and at least two rows by default. Change the count with `--min-side`. Cost grows quadratically with feature count. Start with plausible substitutes. The output shows up to ten examples, one per affected oriented pair. A match may come from an unused split. Local tree nodes and histogram bins can introduce other ties.

The second command reads y only from fit. For d inputs it trains d+1 histogram boosters, including one repeat and d cyclic orders with aligned query columns. A failed repeat check points to nondeterminism. A stable fit with changing forecasts warrants a review of the affected observations. For a native trainer, pass a callable `trainer(X, y)` returning a fresh estimator with `predict(X)` to `ml_system.auto.split_twins.stress`. Keep transformed features and any feature-specific constraints aligned. Avoid selecting a favorable permutation from revealed outcomes.

## Learn weights on aligned development forecasts

```bash
python -m rigorml auto regimes oof.csv query.csv proposals.csv --id row --target y --models tree ridge net
```

The first file has exactly the columns row, y, tree, ridge and net. The second omits y. Use one unique ID per observation with no shared IDs between files. All columns except the ID must be finite numeric values. Verify that every development prediction excludes the relevant unit, group and future observations. The command can check keys and shapes only. It never replaces an existing output.

Use 2–8 models predicting the same scalar on its original scale. For squared loss, `pooled` learns a single convex mixture on the development rows. `conditional` tests two mixtures separated by the median prediction range. Retain the single-model and equal-weight controls. On [eight tasks](benchmarks/system/auto/regimes/README.md) the conditional rule lost on average to the common mixture. Treat both as hypotheses to freeze before independent confirmation.
