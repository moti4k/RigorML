# Learn from a solution after solving the task

[RigorML Lab](LAB.md) · [Reading experiment](READERS.md) · [Temporal study](CONNECTOME.md) · [Action study](FLOW.md)

A teacher may have access to observations that a serving model will never see. A list of model names misses that difference. RigorML records which step produced each input and asks whether changing just that connection helps.

```mermaid
flowchart LR
    A["Independent answer"] --> S["Seal artifact and score"]
    S --> R["Open reference graphs"]
    R --> D["Find missing steps or changed inputs"]
    D --> P["Register a matched comparison"]
    P --> T["Evaluate paired units"]
    T --> H["Hypothesis, failed test or replication"]
    H --> B["Branch B on a different task"]
    N["New independent analysis"] --> F["New decision"]
    B --> F
```

## Keep the timing honest

Start with the task statement, a permitted development set and a named evaluation population. Keep the candidate separate from target writeups and derivative notebooks. Record a score from the trusted grader. The seal contains the artifact digest, the recorded score and declared exposure. Store the returned head outside the study. A local chain detects accidental edits and can be compared with an externally retained digest. It cannot prove the history of what a person or pretrained model has seen.

Use the actual task family slug consistently. Here is the shape of an example record. Replace its illustrative values with your measurement and artifact. Use `prior-exposure` whenever the contest, answers or writeups have already informed development.

```json
{
  "family": "otto-recommender-system",
  "status": "prior-exposure",
  "metric": "recall@20",
  "population": "Illustrative held sessions, replace before recording",
  "score": 0.1,
  "nodes": [
    {"id":"seen","stage":"retrieval","method":"session-item-revisit",
     "label":"Revisit items from the session","requires":[],"evidence":"candidate.py lines 10 to 30"}
  ]
}
```

```bash
python -m rigorml reflect seal work/study own.json --artifact candidate.py
python -m rigorml reflect archive work/study
python -m rigorml reflect diagram work/study > work/methods.mmd
python -m rigorml reflect verify work/study --artifact candidate.py
```

The archive adapter validates the existing ranked reference schema. It reads the requested family after checking the seal. The current snapshot covers **81 reference graphs across 19 slugs** with 372 nodes. Coverage varies. OTTO and ECG have ten ranked graphs each. The two Optiver tasks have two each. A graph may cover only the portion of a solution supported by its sources.

For a separate collection, replace `archive` with `reveal work/study sources.json`. See the [Connectome example](../campaign/connectome-references.json). Direct code citations pin the Git commit and lines. The ranked importer also accepts hashed notebook cells. Reports and secondhand information retain distinct evidence types. A link validates provenance format. Check its substance separately. Keep reported places separate from scoring panels and never infer an effect from rank.

Use common stage and method identifiers for equivalent operations. Inspect the graph before claiming a missing idea. A different label can describe the same operation. Track unknowns explicitly. The comparison distinguishes shared nodes, rewired dependencies, steps absent from the recorded attempt and steps omitted by a source.

## Test one difference

Write a trial before collecting its result. The following example would test the OTTO graph in a separately constructed development replay. It is an illustration, with no associated measured score.

```json
{
  "id":"edge-01",
  "family":"otto-recommender-system",
  "phase":"exploration",
  "source":"entry-1",
  "mechanism":"action-typed-covisitation",
  "control":"One pooled candidate matrix",
  "change":"Split item co-occurrence counts by action, keep the same candidate cap",
  "metric":"mean_reward",
  "split":"Future sessions grouped by user, no future event in the index",
  "constraints":"The catalogue snapshot ends at each cutoff",
  "test":"Recall per held user with the same previously seen item policy",
  "falsifier":"The paired gain interval overlaps zero or recall falls for new items"
}
```

```bash
python -m rigorml reflect register work/study trial.json
python -m rigorml reflect measure work/study edge-01 results/edge-01.npz
python -m rigorml reflect verify work/study --results results --head "$SAVED_FINAL_HEAD"
python -m rigorml reflect lessons work/study --target other-dataset
```

Save the most recent event hash in `SAVED_FINAL_HEAD` after measuring. The trusted evaluator writes a numeric NPZ with unique `unit` IDs, integer `fold` labels, `control` and `candidate` in the same row order. The evaluator is responsible for alignment, component grouping, no overlap and honest timing. Use chronological blocks for serial dependence. Each stratum needs at least two independent units.

| Metric | What each row contains |
| --- | --- |
| `mean_loss` | One loss per equally weighted unit, lower wins |
| `mean_reward` | One utility per equally weighted unit, higher wins |
| `rmse` | One residual per unit, squared then pooled before the root |
| `wp2` | Six additive moments by two targets per sequence. [Paired export](connectome_pairs.py) and [grader](connectome_grade.py) |

Positive gain always favors the new method. The paired percentile interval resamples whole units within strata 2,000 times. It describes this panel conditional on the fitted models. Preserve other prespecified failure criteria, including subgroup harm, separately. Repeating the same benchmark with another seed does not constitute independent transfer.

## Create and transfer a new idea

For a new mechanism, replace `source` with `"analogy":{"origin":"…","mapping":"…","where_it_breaks":"…"}`. Specify an operator, a control that disables only the operator and a way to disprove the mapping. The [November trial](FLOW.md) shows why the ablation and the ordinary control answer different questions.

Use `--analogy` for independent branch A in a hosted Lab run. With `--engine codex` it may select only an implemented recipe. With `--engine author` it drafts executable code subject to review. Add `--study work/study` to send a reviewed, cross-family set of observations to branch B. It receives registered tests, evidence types and measured failures. Only use this with information approved for the hosted model. Held benchmarks with `exclude` cannot import these histories. Add related task names in `lineage` and use the registered slug for the target.

A same-task observation remains a hypothesis. Two positive, disjoint confirmation families with matching interventions and distinct artifacts can earn the descriptive status `replicated-in-supplied-panels`. Negative observations and unresolved studies prevent that promotion. Results never rewrite source or override a protected predictor. Test a new policy on fresh families before adopting it.
