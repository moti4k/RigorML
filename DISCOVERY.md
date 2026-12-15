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
