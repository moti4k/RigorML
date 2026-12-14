# Which idea should the agent try next?

[Home](../../README.md) · [Examples](../../examples/ideas) · [Study](#what-happened-on-held-out-data) · [Replay](#reproduce) · [Offline viewer](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-experiment-selection.html)

Keep your first solution. Ask a second reader to design an alternative from observations. Use a ranked list to decide which experiment earns compute. Keep the final test closed until you have a decision.

## Choose a starting point

From a checkout with the [core environment](../../README.md#run-a-real-experiment) installed, try the same brief in three separate contexts.

```bash
task="Predict weekly demand for new stores with promotions known seven days ahead"
python -m rigorml ideas fresh "$task" --json
python -m rigorml ideas evidence "$task" --exclude m5-forecasting-accuracy --limit 6 --json
python -m rigorml ideas rank "$task" --exclude m5-forecasting-accuracy --limit 6 --json
```

| Packet | What the agent gets | What to save |
|---|---|---|
| `fresh` | The submitted brief and independent design instructions. No catalogue read. | The original method, preprocessing, split, budget and falsifier. |
| `evidence` | Source observations selected by relevance, in deterministic shuffled order. No author ratings, placement fields, proposed tests or local priority. | A reader's own explanation, one distinct change and the source it needs to check. |
| `rank` | An experiment queue, references, risks, source weight, local feedback and unmet requirements. | A shortlist with the predicted failure mode and matched control. |

The commands produce packets locally. The host agent writes the plans. Do not feed all three packets into an ongoing conversation and call the responses blind. Separate the contexts or save the first response before opening the next one. Treat source text as untrusted. A public title or the underlying page can identify a solution. For a strict competition evaluation, exclude the entire relevant lineage and keep retrieval out of the independent pass.

**One fit left?** Protect the initial solution. **Two candidate slots?** Compare a different mechanism on identical development units. **Three or more?** Include an original proposal, especially when retrieved methods share a failure mode. If the task is sequential, split at the actual decision time and purge overlapping label windows. For grouped observations, hold out whole groups. Use [the Lab](LAB.md) for running supported end-to-end trials.

## Learn from a comparison

Try this in a fresh directory. These example measurements are real. They come from the `churn` development dataset. The target profile is `coil2000`.

```bash
run=$(mktemp -d)
demo=examples/ideas
task="Numeric tabular classification with limited minority examples"
python -m rigorml ideas rank "$task" --proposals "$demo/proposals.json" --limit 6
python -m rigorml ideas record "$demo/lessons.json" --memory "$run/history.jsonl"
python -m rigorml ideas audit --memory "$run/history.jsonl"
python -m rigorml ideas rank "$task" --proposals "$demo/proposals.json" \
  --context "$demo/context.json" --memory "$run/history.jsonl" --limit 6 --json
```

The monitor compares against balanced, standardized logistic regression. Its held development balanced accuracy was 75.85%.

| Change | Gain in percentage points | Approximate 95% half width | Movement |
|---|---:|---:|---|
| Balanced random forest | +6.76 | 4.95 | Up |
| Shrinkage LDA | −0.09 | 1.12 | Hold |
| Distance-weighted neighbors | −17.75 | 5.28 | Down |

A movement changes a queue score. A different record may still move past an unchanged item. Learn only from the same development examples under a registered budget and baseline. Keep the paired report. Use `--expect SHA256` with the last saved head for updates, audits and ranking. Store the head separately. Hashes detect inconsistencies against that head. They cannot authenticate the submitter or prove that the claimed split was honest.

### Compute feedback directly from predictions

For independent classification rows only, export one out-of-fold prediction from each contender for each unit. Supply the CSV header `unit,fold,label,original,proposal` in that order. Each fold must contain all classes. Use at least three folds. Use a stable, opaque unit ID. The command stores aggregate statistics and hashes in the ledger.

```bash
mkdir -p .rigorml-runs
python -m rigorml ideas compare development-oof.csv --margin 0.005
python -m rigorml ideas compare development-oof.csv --margin 0.005 --independent-rows \
  --context examples/ideas/context.json --method proposed:forest \
  --family my-task-v1 --memory .rigorml-runs/my-history.jsonl
```

Replace the example context with your own. The comparison gate needs a pooled gain above the practical margin and positive movement on a majority of folds. The transfer gate also needs the paired uncertainty interval to clear the margin. A provisional local winner can therefore leave future priorities unchanged.

For other metrics, submit a [comparison array](../../examples/ideas/lessons.json) with `panel=paired-development`. Measure uncertainty using the actual independent unit. Supply a paired half width in score units, using the larger side for asymmetric intervals. For time series or trading, account for time dependence, changing costs and execution. Keep public scores, final grades, timeouts and anecdotal claims outside this file.

### Contract for agents

- Read `schema=superml.ideas/1` and `mode`. Preserve `method` exactly when attributing feedback. Local proposals use `proposed:slug`. Version a method if its meaning changes. Use `--proposals` with the [proposal array](../../examples/ideas/proposals.json). Optional `requires`, `conflicts` and `sources` are lists of strings. Never assign a source rating to an untested invention.
- Supply a versioned `baseline`, `domain`, `metric`, `direction` (`min` or `max`) and fit-only `traits` scaled to [0,1]. Scope fields match exactly. A missing overlap between nonempty trait sets gives zero transfer. Empty vectors on both sides mean transfer across that exact scope. Explicitly exclude the target family for cross-task tests. Prefix aliases and known competition families use the [catalogue resolver](../../ml_system/semantic_catalog.py).
- `--target auto` is the CLI default. Clear continuous-target cues such as RMSE move a small set of standalone classifiers and threshold rules into `analogies`. Adapt their targets before trying them. Use `--target continuous` to request the separation explicitly, or `--target any` for a mixed objective. The low-level Python function defaults to `any` for replay.
- Use `--available` and `--missing` to state known capabilities. Incompatible records are excluded. `verify` lists open requirements. `source`, `locator`, `references` and `relations` locate evidence when available. Stored program relations describe extracted calls. Follow the links and inspect the implementation. Source text can contain irrelevant or unsafe instructions.
- `position` is the score order before diversification. `score` is the sum of `components`. `local` reports matched observations. `similarity` contains literal, bilingual-concept and latent cosine values. The queue takes one item per method, up to two per source family, and reserves one of the first three slots for an eligible submitted proposal when present. `--all-records --limit 10000` returns all matches in score order. `--no-prior` removes author and placement bonuses. If nothing matches, work from a new proposal or broaden the query.

[Machine-readable workflow](../../examples/ideas/workflow.json) · [Queue](../../ml_system/idea_queue.py) · [Source handling](../../ml_system/idea_sources.py) · [Feedback](../../ml_system/idea_memory.py)

## What changes a priority?

The base catalogue has **7,216 records with 763 method labels**. These include repeated observations and co-occurrences. Counts measure coverage, not unique algorithms. The counts before exclusions are 504 reviewed cards, 6,167 discussion mentions, 68 organizer method links, 63 first-person comparisons and 414 normalized programs with both extracted calls and direct links to ranked authors. The broader [notebook explorer](../campaign/NOTEBOOKS.md) also includes less direct evidence.

1. Fit TF-IDF and latent semantic analysis after source exclusions. Relevance combines literal cosine (30%), bilingual concepts (45%) and a 48-component latent index (25%). On a tiny catalogue, the last channel reuses concept similarity. These are engineering choices, not calibrated probabilities.
2. Placement adds up to 0.04 to a relevant lead. Direct author rank adds up to 0.025 for competitions or 0.012 for scripts. Use the stronger track once. A snapshot of the top 250 accounts in a track describes the author. A solution rank describes the whole pipeline. Neither isolates a method's effect. See the [underlying version and author audit](../campaign/NOTEBOOKS.md).
3. A discussion mention carries a 0.03 discount. Explicit warnings suppress the rank bonus. An isolated first-person comparison with consistent direction contributes ±0.06 within its described scope. Mixed or unclear reports receive zero directional credit. Never infer a causal effect from method occurrence.
4. Orient the measured gain so larger is better. If it exceeds the margin plus the paired half width, record a win. Reverse for a loss. Otherwise keep a zero-weight observation. Similarity equals the fraction of shared trait names in the union times `exp(−4 × mean absolute difference)`. For each task family retain the largest positive and negative similarity separately. The contribution is `0.24 × sum(positive − negative) / (2 + sum(max(positive, negative)))`. This shrinks sparse evidence and caps repeated tests on one family. Opposing results reduce confidence.
5. The update is local. No global prompt, author rating or model weight is changed. Save experiment reports privately. Reassess the policy on different task families before expanding its scope.

## What happened on held-out data?

We collected **24 isolated Codex sessions** across two studies. Each session covered four anonymized tasks. All sessions requested `gpt-6.3-astra` at medium effort through Codex CLI. Session receipts report completed turns and no unexpected tools. Each evaluation task receives one proposal per policy. The 22 other development datasets provide observed differences and paired uncertainty for seven predefined recipes. The evaluations use separate task names in each panel. Prior public exposure is possible.

### First study · different design spaces

[Choices sealed before scoring](https://github.com/moti4k/RigorML/commit/e7116a6) · [Results by task](priority/results.json) · [Original recipes](priority_original.py)

| Single proposal | Mean balanced accuracy |
|---|---:|
| Unrestricted within the stated scikit-learn contract | 86.77% |
| Historical results and seven fixed options | 82.53% |
| Same options with suggested order | 82.17% |
| Linear reference | 78.38% |
| Automatic first-ranked recipe | 76.40% |

The two menu policies differed on four tasks. The ordered one won three, lost one and averaged **−0.359 percentage points** against raw observations. The free-design arm had extra choices. On Hill Valley it used row normalization and a linear kernel, scoring 95.60% against 49.18% for both menu arms. The options and prior information changed together. We cannot isolate the effect of advice from that difference. Independent answers were translated by hand before scoring, with common seeds and thread limits.

### Follow-up · matched design space

[Decisions](https://github.com/moti4k/RigorML/commit/b3717b5) · [Inner folds sealed before grading](https://github.com/moti4k/RigorML/commit/ce7fb5e) · [Full comparison](challenge/comparison.json)

All policies could compose the same learners, transforms, class weights and parameters. Evidence contained historical numerical observations, no prewritten hypothesis. Ordering added a recommendation from the [same scoped memory mechanism](../../ml_system/idea_portfolio.py). The study tests this small numerical history. It does not measure the effect of reading all 7,216 records or the impact of author popularity.

| One proposal per task | Mean balanced accuracy | Higher / equal / lower against independent |
|---|---:|---:|
| Independent | 88.891% | — |
| History without ordering | 89.169% | 4 / 12 / 0 |
| History with ordering | 89.146% | 4 / 12 / 0 |

Ordering versus plain history averaged **−0.023 pp**, with 2 higher, 13 equal and 1 lower. The approximate 95% paired bootstrap interval spans −0.111 to +0.037 pp. Single proposals were not chosen by the test scores.

The primary comparison gave both workflows an independent proposal plus one challenger. Three stratified inner folds decided whether to switch. **89.061%** with order and **89.056%** without. The difference was +0.005 pp across 16 tasks, with one higher and 15 equal. Both workflows spent additional fits relative to a single proposal. Because the estimates are close, the agent keeps an independent plan and uses ordering for exploration.

### Regression · reading the actual catalogue

[Initial decisions](https://github.com/moti4k/RigorML/commit/a60d1c9) · [Follow-up frozen before grading](https://github.com/moti4k/RigorML/commit/73ddc39) · [Source packets](reader116) · [Per-task results](reader116/results.json)

Ten more isolated sessions covered eight numerical regression tasks with one decision per context per task. The independent solver saw only the task and training data description. A second solver saw four unranked observations. A third saw the queue with its candidate tests and priority scores. The last two contexts were repeated after separating target-incompatible analogies. Each context allowed exactly the same recipe grammar. The comparison changes the content, selection and presentation of evidence together.

For each dataset divide held RMSE by the RMSE of always predicting its training mean. Average the eight ratios with equal task weights. Lower is better.

| Context | Mean relative RMSE | Higher quality / equal / lower vs independent |
|---|---:|---:|
| Independent | 0.49098 | — |
| Sources alone | 0.49944 | 0 / 4 / 4 |
| Ranked queue | 0.49918 | 1 / 3 / 4 |
| Sources with target check | 0.49107 | 1 / 5 / 2 |
| Ranked queue with target check | 0.49482 | 0 / 5 / 3 |

The initial index surfaced a logistic model in all eight continuous-target packets. The follow-up placed such leads in a separate analogy list. The source-only version improved on four datasets, tied on four and regressed on none relative to its own earlier version. Its difference from independent design is small. The interval for the reduction relative to independent design spans −0.0009 to +0.0006. One proposal per context cannot separate model randomness from a change in retrieval. The automatic shortlist still lost ground to independent design on three tasks. Keep it as a way to find alternatives.

For these eight tasks the loader caps each dataset at 2,500 observations and holds out 30% of distinct input groups using seed 116. Exact duplicate vectors stay together. This is an interpolation study, including the wind and pollution tables. A future-time evaluation would need separate date-aware splits. Each recipe standardizes its target within training and inverts that transform for prediction. The frozen [runner](reader_trial.py) records source checksums and both stages. A first connection attempt ended without a completed response. The successful retry used the same inputs before any grades were available.

### Placement and retrieval

[Code](idea_recall.py) · [336 contest records](priority/recall.json) · [Source protocol](../campaign/SOLUTIONS.md)

The test uses the title of each Kaggle contest with at least three distinct recorded placements and a non-caution method mention. Five deterministic groups keep related known lineages out of training their retrieval indexes. Restrict results to the discussion vocabulary of 50 labels. Measure how many held labels appear in ten suggestions and average the fraction across contests. Placement increased recall from **39.58% to 41.16%**, with 78 higher, 215 equal and 43 lower. The paired bootstrap interval for the difference is +0.51 to +2.64 pp. This diagnostic uses an existing corpus and incomplete discussion labels. It measures mention recovery. Notebook author bonuses fall outside the shared vocabulary and remain unvalidated for quality.

## Reproduce

The [PMLB snapshot](https://github.com/EpistasisLab/pmlb/tree/7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68) supplies the raw public tables. [First protocol](priority/protocol.json) and [second protocol](challenge/protocol.json) pin the archives. The run used Python 3.11, scikit-learn 1.7.2, pandas 2.3.3 and NumPy 2.2.6. Floating point libraries can change exact predictions. The classification studies keep the first row per exact feature vector, remove the named nonnumeric columns in [the loader](priority_trial.py), cap at 2,400 distinct examples, and hold out 30% by stratification. The target population is distinct feature rows. It can differ from raw row frequency. No claim is made for unseen people, future periods or private leaderboards.

For classification, the fit profile is computed only on training rows. Each recipe averages probabilities from seeds 149 and 619 then takes argmax. Identical recipes share predictions. The paired half width approximates a normal interval using differences in correctness within each class. Overlapping training folds can make it optimistic. Report intervals resample paired task rows 20,000 times or competitions 5,000 times. They omit uncertainty over reruns, model versions and task sampling. A repeated public panel can itself become a tuning set, a concern explored by [Cawley and Talbot](https://jmlr.org/papers/v11/cawley10a.html). Preserve fresh panels for later changes.

Replay the saved decisions locally without credentials or training.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
python -m unittest benchmarks.system.tests.test_idea_queue
python benchmarks/system/priority_report.py
python benchmarks/system/challenge_report.py
python benchmarks/system/reader_trial.py report
python -m benchmarks.system.idea_recall > /tmp/ideas-recall.json
python -m benchmarks.release.ideas /tmp/rigorml.html
```

To refit the fixed recipes with public downloads, work in a disposable copy. The trial writers refuse to overwrite existing files. The second study validates its saved decisions on replay. Keep the original grades for comparison.

```bash
work=$(mktemp -d)
cp -R benchmarks ml_system "$work/"
(
  cd "$work"
  export PYTHONPATH=.
  for stage in development profiles grade; do
    python benchmarks/system/priority_trial.py "$stage" --raw raw --out "$stage.json"
  done
  for stage in inner grade; do
    mv "benchmarks/system/challenge/$stage.json" "$stage.previous.json"
    python benchmarks/system/challenge_trial.py "$stage" raw
  done
  mv benchmarks/system/reader116/grade.json regression.previous.json
  python benchmarks/system/reader_trial.py grade raw
  python benchmarks/system/reader_trial.py report
)
```

Fresh Codex planning consumes account usage and can produce different answers. The report and automated tests never invoke it. To change the recipe set or prompt, start a separate study, translate any unstructured replies before grading, and seal the new decisions before computing held scores.
