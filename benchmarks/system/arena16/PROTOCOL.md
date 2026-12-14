# Lab Arena study · frozen comparison

## Question

Does a guarded search improve on a portfolio selected from the same development units? A wider menu, a good first proposal and a better final answer are different outcomes. The primary comparison is `arena` against `strong`. A positive paired interval on new task families and no unresolved evaluation errors are required before claiming a general gain. Pilot results are exploratory.

## Sampling and labels

The [input manifest](sources.json) fixes 12 pilot and 30 further tasks, each with a separate source file, except the image tasks which each use one image and one label archive. These are small custom problems. Their PMLB names are disjoint from the v1.5 Deep EDA study. Previous exposure of humans, agents or pretrained models to public data and related families cannot be ruled out. No Kaggle or MLE-bench placement is inferred. See [the adapter](data.py) for sampling and columns.

* Use at most 1,200 rows. Split whole input signatures or user slates into 60% search, 20% check and 20% audit. Search predictions use three out-of-fold fits. Repeat with split seeds 160 and 1160. Forecasts have one chronological layout with three expanding origins. Their inputs include earlier observed values. This models rolling one-step prediction with prompt feedback.
* Use log loss for classification, RMSE for regression and 1 − NDCG@10 for the comparison of movies already rated by each held user. Report NDCG itself in raw scores. Each slate has 12 rated items. The model sees genre indicators. No access to other users' labels at prediction time.
* Portfolio options are the same fold-fitted linear model, histogram boosting, their equal average and any domain starter. The original v1.5 guarded Deep EDA feature selector is a separate control where applicable, with the text conversion fix. Each final fit uses only search. Preprocessing, feature proposals and host context exclude check and audit labels. Class support and schema validation precede masking.
* All policies select on check. This makes check an optimization set. Selection intervals provide heuristics. All audit predictions are hashed before scoring. Grouping by unique input does not guarantee independent participants, related source datasets or chronological stationarity.

## Interventions and costs

1. Preserve the best check starter as `strong`. Probe one residual, literature and analogy operator independently. Spend attempt four adaptively using previous gain, cost and new predictions. Compare to round robin, three family-matched random orderings and an ablation of development memory. Memory reads paired pilot check comparisons only. Exclude the current family. The proposal study uses a fixed bibliography. Full-library lookup is an optional product path outside this trial.
2. `arena` requires a relative reduction above 0.5%, paired lower screening bound above zero against the parent and starter, and a matched marginal ablation for interactions. `open` keeps the practical margin. After the pilot, add `stable` requiring gains above that margin on both check halves. Compare their decisions without changing the primary rule. The pilot has been used for design, including the comparison of gates.
3. On the first split, compare a direct Codex choice, a Codex council and the offline first proposal on the same limited menu. A direct session picks one experiment. Three isolated branches, a critic and an engineer select one for the council. A batch contains six anonymous profiles and no task names, raw rows or holdout scores. Target the same CLI default model and low effort. The panel spends five calls versus one. Record timings and token usage. Evaluate both the raw idea and the output after the same guard. This tests proposal choice, not end-to-end autonomous agents.
4. CPU numerical work shares a prediction cache and charges the first measured recipe cost on replay. Count a full batch's host time against each task's allowance, with actual aggregate host usage reported separately. Use 300 seconds maximum per trajectory, one computational thread per worker. The search target is 20% start, 40% exploration, 25% confirmation, 15% export reserve. Fits are non-preemptive. The study ends at the small fixed menu, with no synthetic 20- or 60-minute observations. No same-token or full-hour claim. Identical replay scores can have different charged latency.

## Aggregation

For each split let `a` be the reference loss and `b` the candidate loss. Use `200 × (a − b) / (a + b)` with zero for an exact double zero. Average within task, then across tasks. Count a practical tie within ±0.5 symmetric percentage points. Also show exact changes and worst regressions. Use the mean loss of three random schedules as a comparator, without averaging their predictions. Report a descriptive 95% paired percentile interval from 10,000 task resamples with seed 160. Small related populations limit inference. Secondary comparisons are descriptive. A changed proposal, a different prediction and measurable improvement have separate counts.

## Research lineage

[MLE-STAR](https://research.google/pubs/mle-star-machine-learning-engineering-agent-via-search-and-targeted-refinement/) motivates targeted changes and block removal. [Toledo et al.](https://arxiv.org/abs/2507.02554) motivate testing search policy separately from operators. [TabRepo](https://arxiv.org/abs/2311.02971) motivates numerical prediction replay. [TabArena](https://arxiv.org/abs/2506.16791) motivates budget and ensemble controls. [Cawley and Talbot](https://www.jmlr.org/beta/papers/v11/cawley10a.html) motivate keeping a last scoring panel outside adaptive choices. The implementations here are local experiments.
