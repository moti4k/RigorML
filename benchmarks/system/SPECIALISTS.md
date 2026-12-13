# Development discovery and specialist selection

[Discovery](../../ml_system/discovery.py) reads the supplied development frame. [Routing](../../ml_system/specialists.py) consumes development traits and explicitly supplied paired history. Keep history, routing, past scores, source identifiers and search results out of branch A until its proposal is sealed.

## Inspect the data

```python
from ml_system.discovery import analyze
from ml_system.specialists import route

profile = analyze(development, target="label", metric="auc", task="classification",
                  time="event_time", group="account", seed=42)
profile["family"] = "source-07"
choice = route(profile, history=approved_development_records)
```

Use only eligible predictors and the declared target and split keys. Each predictor gets a summary and flags. The result contains column names but no example rows, text fragments, class labels or category values. Keep sensitive names out of exported schemas. Neither function fetches an archive.

| Check | Interpretation and limits |
|---|---|
| Split | Withhold roughly a quarter of complete dates, groups or shuffled rows. When both keys are present, remove from fit every entity seen in the later slice. If that leaves too few observations, the supervised probe is unavailable. |
| Structure | Count repeated predictor signatures, conflicting targets, signatures crossing the boundary, repeated events, constant and duplicate columns, near-unique IDs and possible target proxies. Check actual feature availability manually. |
| Marginal effects | Compare smoothed fit-only bin means with a constant control and a linear fit. Check missingness alone, unseen categories, distribution changes and reversals of association. A weak Pearson coefficient can coexist with strong nonlinear signal. |
| Geometry | Singular values estimate effective rank. Distance correlations use at most 192 fit rows. These statistics are descriptive and the panel is selected using development data. |
| Interactions | Compare joint bins with the stronger of a constant, either single input and an additive control. Report both one-input ablations. The panel combines strong marginal candidates with a seeded sample to include inputs that only help jointly. |
| Text | All detected text columns get length and word statistics. A bounded sparse word model tests signal beyond a length-only screen. |

The supervised checks use at most 1,536 fit rows and 512 check rows. Classification uses a squared probability loss for up to 32 classes. Regression uses squared error after scaling. These diagnostic losses can differ from the requested task metric. The report lists the actual coverage, limits and omitted observation count. Up to 14 inputs enter the pair panel, giving at most 91 comparisons. Up to six text fields enter the lexical probe, using 512 characters per document. Proxy warnings and repeated rows require investigation. They do not prove leakage.

Treat the check slice as part of search. Each observation suggests an ablation. Recheck it using fresh independent units, causal feature availability and the contracted metric. The code cannot tell whether a caller passed held rows under a development name.

## Choose a specialist

The registry returns search queries, checks and model suggestions for branch B. It does not install a model or confer permission to access a source. The runner must enforce the task's model, data, time and group restrictions for every route.

| Mode | Decision |
|---|---|
| `general` | Fixed baseline with zero paired gain. |
| `static` | First eligible registry entry in order of retrieval, vision, text, temporal, grouped, tabular. Unrecognized structures use general. |
| `probe` | Compare all eligible specialists with a general baseline using separate development probes in `profile["probe_gains"]`. Missing probes or a gain margin under 0.01 against the best alternative, including general, cause a fallback. |
| `learned` and `auto` | Use the mean gains of structurally similar source families from previous paired trials. Uncertain decisions return general. |

For learned routing, a source family must be supplied. Assign a common canonical family to aliases, derivatives and reformulations of the same underlying source. The router normalizes case, surrounding whitespace and Unicode. It cannot infer shared lineage from an unrelated name. Each task ID must belong to one family.

The selector removes the entire current family, requires equal budget and version labels, and computes Jaccard similarity over a fixed allowlist of structural traits. It ignores descriptions, identifiers, fitted parameters, raw observations and result fields as features. Similarity must reach 0.5. Gains are averaged over seeds within tasks, then tasks within families. A candidate needs at least three other families, positive mean gains in at least 75% of them and mean gain of at least 0.01. If two supported candidates differ by less than 0.01, the selector abstains. These conservative defaults are heuristics, not confidence bounds.

## Evaluate a policy

```python
from ml_system.specialists import evaluate_routes

record = {
    "family": "source-01",
    "task_id": "source-01-project-3",
    "seed": 41,
    "traits": ["tabular-input", "time-order", "supervised-regression"],
    "specialist": "temporal",
    "gain": 0.04,
    "valid": True,
    "budget": "one-cpu-60s",
    "version": "release-1",
    "probe_gain": 0.02,
    "scope": "development",
}
report = evaluate_routes(records)
```

Supply one record per specialist compared against general on the same task, seed, split, population and resource contract. Measure the same release, including its code and skills. Charge data analysis and short probes to the total budget. If a probe changes the remaining fit budget, measure the final outcomes under that reduced allowance. The replay has no independent clock and cannot certify resource equality.

Use a preregistered gain scale in [−1, 1], positive when better. For a nonnegative loss, one option is `(general_loss - candidate_loss) / (general_loss + candidate_loss)`, with a tie at two zero losses. For scores already bounded in [0, 1] where higher is better, use candidate minus general. Record terminal candidate failures with `valid=False` for a gain of −1. An unmeasured result is different from a failed trial. Include a `general` row with zero gain to retain a task without specialist measurements.

`task_id` defaults to family, `seed` to 42 and `valid` to true. A supplied scope must be `development` or `development_only`. Only use history approved for transfer. Withheld evaluations must stay outside the router. A missing scope or label cannot establish approval. Pass any budget and version labels in the live profile as well. If a field is omitted on one side and supplied on the other, those observations provide no support.

`evaluate_routes` holds out one whole source family for each decision. Inspect direct specialist results on their eligible tasks, then the policies on the full mixed series. Probe results appear only when probe gains were supplied. Counts are per task and seed. A wrong assignment means the chosen candidate did worse than general, including a failed run. Fallbacks remain in the denominator at zero gain. Missing chosen outcomes reduce coverage and make the affected family and overall means unavailable. Inspect missing counts before comparing policies. Reserve a further independent series for release decisions.

[Discovery tests](tests/test_discovery.py) cover nonlinear effects, text, interaction controls, incomplete splits and leakage flags. [Routing tests](tests/test_specialists.py) exercise actual small fits from five synthetic mechanisms, family exclusion, uncertain decisions and harmful assignments. They verify the machinery. They do not establish superiority on external tasks.

```bash
python -m unittest benchmarks.system.tests.test_discovery benchmarks.system.tests.test_specialists
```
