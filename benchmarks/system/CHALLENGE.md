# Can research beat the agent's first model?

[Guide](../../GUIDE.md) · [Control source](challenge/control.py) · [Alternatives](challenge/alternative.py) · [All 16 results](challenge/results.json)

Codex or Claude writes a standalone first solution. Keep it runnable. Only then open the research library, inspect errors and try other designs. A decision can retain that model, including its exact weights. This lets a good first answer survive a weak search.

```mermaid
flowchart LR
  A[Agent's first script] --> B[Fit and save control]
  B --> C[Development EDA and reading]
  C --> D[Independent and sourced tests]
  D --> E{Clear winner on development?}
  E -->|No| H[Retain control]
  E -->|One| F{Confirm on separate rows}
  F -->|Unclear| H
  F -->|Pass| G[Keep replacement]
  H --> I[Lock decision]
  G --> I
  I --> J[One audit and lesson]
```

## Run from the checkout

Write `contract.json` before fitting. The example uses one numeric target, chronological rows and a previously known state named `season`. The guard is optional. For an independent sample, set `split` to `iid` and omit `time`, `gap` and `guard`. For repeated entities use `split` equal to `group` with a `group` column. Drop all unavailable inputs and identifiers explicitly.

```json
{
  "task": {"name": "rentals", "target": "count", "metric": "rmse", "split": "time", "time": "day", "gap": 1},
  "brief": "Forecast hourly rentals from calendar values available at issue time",
  "guard": ["season"], "folds": 3, "max_fits": 12, "seed": 42,
  "min_units": 8, "time_block": 7, "margin": 0.0, "timeout": 1800
}
```

```bash
python -m superml challenge start run --contract contract.json --csv train.csv \
  --script benchmarks/system/challenge/control.py --idea "Calendar interactions from a forest"
python -m superml challenge research run
python -m superml challenge add run --name additive --recipe linear_onehot \
  --origin independent --idea "Smoothing rare calendar states reduces variance"
python -m superml challenge add run --name trees --recipe hist_ordinal \
  --origin data --idea "Thresholds can model demand peaks"
python -m superml challenge decide run
python -m superml challenge audit run
python -m superml challenge predict run --csv future.csv --out predictions.csv
python -m superml challenge predict run --csv future.csv --out original.csv --baseline
```

Substitute the host's own `--script initial.py` for the example. Challengers can also supply `--script alternative.py`. Implement `fit(x, y, *, metric, seed)` with fold-local transforms and return a joblib-serializable object. Regression requires `predict`. Classification requires `predict_proba`, sorted `classes_` and one probability per class. Predictions follow input order. Use the same class and feature order at serving. The CSV adapter supports tabular and short text tasks with one target. It assumes rowwise predictions. For future entities first seen in the evaluation window, use a time split with a group key. See the [Lab contract](LAB.md#evaluation-contract). Stateful inference, retrieval, generation and raw images need a native evaluator with equivalent checks.

Use `--origin paper|competition|prior` with `--source` or `--origin data|independent`. Preserve one idea derived from the error analysis and one from a different mechanism if budget permits. Inspect `research.html` and `research.json` for development checks, papers and competition paths. A corrected `research --brief` is recorded separately before any challenger. A prior completed run can supply hypotheses via `research --prior OTHER_RUN` on a different file with a matching split, objective and modality. Review semantic compatibility. With `exclude` set to contest slugs, this memory is disabled. Skip retrieval altogether if the protocol requires full blindness.

## Delayed inputs and variable label maturity

For a chronological contract optionally add top-level `"available_at": "published"` and `"label_end": "resolved"`. Store the latest actual release time of any input in `published` and the time when the full target could be computed in `resolved`. Use one numeric time unit or unambiguous UTC timestamps throughout. Release cannot follow the decision. A serving file must include the release and decision clocks when the release check is configured. It never needs targets or their future timestamps.

The runner applies the fixed gap, then removes every training instant with at least one label unavailable strictly before the next partition begins. This also applies between confirmation and audit and inside each development fold. Equal timestamps stay together. The status shows total excluded outer rows. These checks rely on correctly reconstructed clocks. A raw event timestamp cannot establish when a revision arrived. The original C109 sample did not include these additional columns.

## How a replacement earns its place

- Set aside the last quarter of observed time units or a seeded quarter of independent units. Reserve another quarter of the remainder for confirmation. Integer counts round down with at least one held unit. In time mode, remove `gap` observed keys before each boundary, including every expanding development fold. Choose the gap using label maturity, publication delays and the horizon.
- Each attempt costs `folds + 1` pipeline fits including the saved development model. Failed and interrupted challengers spend the reserved charge. The cap counts calls to the fit interface. Review internal tuning and model work separately. `timeout` limits a worker in seconds. `status` shows receipts. The control is available to `predict` immediately.
- Recompute the metric on pooled out-of-fold predictions. Require improvement above `margin`, a majority of improved folds and an improved latest temporal fold. Choose one by pooled gain with a deterministic name tie break. Seal the shortlist before confirmation. Selection on many noisy estimates can overfit [Cawley and Talbot](https://jmlr.org/papers/v11/cawley10a.html).
- Compare that one model with the control using 1,000 paired bootstrap draws over rows, entities or blocks of successive time keys. Both the gain and the lower endpoint of the central 95% interval must exceed the margin. Require at least eight units and 95% valid draws. Block length needs domain justification. Dependence and regime change can invalidate the uncertainty estimate.
- Optional `guard` names discrete states available at prediction. During confirmation, rows with unseen training states use the control. At audit and serving, each declared value must have occurred in both training and confirmation. Otherwise return the control on that row. This is a marginal support check. New combinations of known values and changes within states can still be harmful.
- Grade the locked decision once. No refit on the remaining labels, rescue after a loss or selection among rejected models. `lesson.json` records changes and failures. Repeating the commands reuses frozen decisions. Fresh evidence requires fresh evaluation units.

## Boundaries

Run only trusted scripts and models. The worker receives development labels and no later labels. Default isolation requires macOS sandbox-exec or Linux Bubblewrap and tests access to the source file, run folder and network. Mask other copies with repeated `--hide FILE`. The worker sees all development rows and may read other local paths. Review preprocessing and possible alternate copies. The parent prepares partitions and calculates scores. The checks detect accidental changes. They cannot establish trust in malicious code or an operator with access to the run folder. `--isolation phases` explicitly disables OS isolation for trusted local tests. Keep the private run folder, inputs and model environment available for replay. Never publish raw inputs, row-level forecasts or serialized models from sensitive tasks.

## C109 · 13 December 2026

[Protocol](../../experiments/journal.md) · [Runner](challenge_study.py) · [UCI sources A](decision_data.py) · [UCI sources B](decision_validation.py)

Nine public datasets, 16 panels, 192 pipeline fits, zero failures. All original models were saved before retrieval and all decisions were frozen before grading. Eight finalists reached confirmation. Four had unresolved margins and two YouTube panels had only one held video. Sixteen panels overlap across seeds. The current Codex session knew these datasets and had access to previous work. This comparison measures a fixed pipeline and its replacements. It cannot establish a win rate against independent plain Codex sessions or the effect of research at equal compute.

| Panel | Audit metric, lower is better | Original | Decision | Gain |
| --- | --- | ---: | ---: | ---: |
| Ionosphere 1091 | Log loss | 0.248288 | 0.231013 | +0.017275 |
| Seoul 1091 | RMSLE | 0.696032 | 0.837294 | −0.141262 |
| Remaining 14 | Same original model retained | | | 0 |

The Seoul change beat the forest by 0.02382 RMSLE on summer confirmation. That window contained no service closures. The audit was entirely in autumn with 247 closed hours. On operating hours alone RMSLE rose from 0.73908 to 0.85656. This is a post-audit diagnostic. It cannot isolate a single cause. The optional state guard was added after the experiment and received no credit in C109.

Reproduce in a new private folder. The loaders use pinned UCI inputs. Run `python -m benchmarks.system.challenge_study /path/to/study controls` then repeat with `research`, `compete`, `decide` and `audit`. Compare scores and forecast digests with the published record. Timing and serialization hashes can vary across machines.
