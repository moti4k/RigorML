# Should you keep an individually weak classifier?

[Protocol](PROTOCOL.md) · [Seed correction](REPEAT.md) · [Larger tasks](TRANSFER.md) · [All fold scores and weights](results.json) · [Binary ranking study](../tabular_replay/README.md)

A small RigorML adapter ran through [AMLB](https://www.jmlr.org/papers/v25/22-0493.html) in local mode. The metric was **multiclass log loss**, lower is better. The three columns share every fitted model. The adapter returned the stack to AMLB. A separate program reproduced its score to AMLB's six significant digits on **230 of 230** outer folds and scored two controls.

| Ten-fold mean | Inner winner | Equal average | RigorML stack |
|---|---:|---:|---:|
| [car](https://www.openml.org/t/359960) | **0.10428** | 0.17661 | 0.10489 |
| [cmc](https://www.openml.org/t/359959) | 0.95699 | 0.96943 | **0.92775** |
| [cnae-9](https://www.openml.org/t/359957) | 0.19733 | 0.21971 | **0.17272** |
| [eucalyptus](https://www.openml.org/t/359954) | 0.77334 | **0.73291** | 0.73815 |
| [mfeat-factors](https://www.openml.org/t/359961) | 0.09339 | 0.16757 | **0.08485** |
| [micro-mass](https://www.openml.org/t/359953) | 0.63724 | 0.53371 | **0.49696** |
| [segment](https://www.openml.org/t/359963) | **0.09352** | 0.12010 | 0.09502 |
| [steel-plates-fault](https://www.openml.org/t/168784) | 0.58219 | 0.58332 | **0.56086** |
| [vehicle](https://www.openml.org/t/190146) | 0.47161 | 0.47637 | **0.46100** |
| [yeast](https://www.openml.org/t/2073) | 1.08386 | **1.01948** | 1.02174 |
| **Mean, each task once** | 0.49938 | 0.49992 | **0.46639** |

The stack won 8 of 10 comparisons against each alternative. Against the inner winner its mean reduction was 0.03298 (95% task bootstrap interval 0.01244 to 0.06099). Against equal weights it was 0.03353 (0.01711 to 0.05075). Both Holm-adjusted sign-test p-values were 0.21875. The bootstrap measures magnitude and the sign test counts directions. The largest loss against equal weights was 0.00523 on eucalyptus. The first schedule, with seed 5151 throughout, had mean losses of 0.50433, 0.49974 and 0.46828. Identical predictions on fold zero were checked on each dataset. The schedules share the same 14,169 examples.

## Does the same procedure work on larger tasks?

We froze a second size band after the first experiment. These extra public tasks have 14,202 outer predictions in total. The recipe is identical. The weights are fitted again inside each fold.

| Larger task | Inner winner | Equal average | RigorML stack |
|---|---:|---:|---:|
| [dna](https://www.openml.org/t/359964) | 0.27066 | 0.21259 | **0.17201** |
| [first-order-theorem-proving](https://www.openml.org/t/359969) | 1.34543 | 1.08431 | **1.07406** |
| [wine-quality-white](https://www.openml.org/t/359974) | 0.78501 | 0.80321 | **0.73740** |

Both contrasts won on three tasks (adjusted p = 0.5). The largest reduction against a single model came on theorem proving. Equal averaging already delivered most of it. These samples do not establish a universal policy.

## Which classifier can we afford to remove?

On micro-mass the best individual on each inner validation was always a tree ensemble. Logistic regression ranked last on every fold and still received **55.8%** of the stack on average. We registered a [retrospective ablation](ABLATION.md) after seeing this pattern, replayed all 130 folds on the increment schedule and required identical original forecast and target hashes. The reduced stacks were fitted again on the same inner rows.

| Removed from micro-mass | Outer log loss |
|---|---:|
| None | 0.49696 |
| Logistic regression | 0.63598 |
| Random forest | 0.50422 |
| Extra trees | 0.49472 |

Across the ten small tasks, dropping the worst individual increased mean loss by 0.01567. Excluding micro-mass leaves about 0.00196. On the three larger tasks mean loss rose by 0.00912. This pattern is uneven. The extra-trees removal above slightly helped. Neither choosing a removal after inspecting the test nor interpreting the weights as causal importance is justified. The [fold-level ablations](ablation.json) include a descriptive tail slice selected by the single model assigning less than 5% to the observed class. It has only two micro-mass rows. Repeating the original fits and learning all three reduced allocations took another 149.7 seconds. [Check your own frozen stack](../../../../OPEN.md#does-a-weak-model-help-the-mixture).

## Reproduce from a fresh workspace

Use data you have permission to process. We selected all 13 multiclass tasks below 8,000 rows in the intersection of [OpenML suite 271](https://www.openml.org/api/v1/json/study/271) and [TabRepo's task metadata](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/data/metadata/task_metadata_244.csv). Each OpenML dataset had a public license field at inspection. Check original provider terms. Keep all data, predictions and output folders local. This recipe uses the public OpenML inputs, not the TabRepo predictions. The binary replay covers the complementary tasks.

On Linux with Python 3.11.15, start at the RigorML checkout. Use a disposable working directory. We used uv for dependency resolution with the pinned AMLB requirements plus pip and setuptools. A first setup attempt without pip failed on import. Use default setup on a fresh checkout. The harness writes setup metadata in its own folders. No cloud job or leaderboard submission is involved.

```bash
work=$(mktemp -d)
git clone https://github.com/openml/automlbenchmark.git "$work/amlb"
git -C "$work/amlb" checkout dfe8d21871e2dec2b7cab6c9fbfe3575ce4dadc6
uv venv --python 3.11 "$work/env"
source "$work/env/bin/activate"
uv pip install -r "$work/amlb/requirements.txt" pip==24.3.1 setuptools==75.8.0
bash benchmarks/system/auto/amlb_local/replay.sh "$work/amlb" "$work/trial"
```

The [adapter](extensions/RigorPanel/__init__.py) uses the harness's encoded feature schema. For categorical features this ordinal encoding can hurt a linear model. Medians and scaling are fitted inside each training part. We compare logistic regression, random forest and extra trees in that order. The [existing optimizer](../../../../ml_system/auto/stacking.py) fits a nonnegative vector summing to one on three inner folds. The adapter saves choices and probabilities before reading the outer targets for scoring. The process can access both partitions. This is a local method comparison, without adversarial isolation, an agent competition or a standard AMLB resource track.

One numerical thread and one job at a time, 120 seconds allowed per fold. Initial wall times were 121.3 s (constant), 84.1 s (increment) and 92.2 s (larger), including harness startup and downloads where needed. AMLB's rounded job durations summed to 79.2, 78.4 and 59.6 s. The longest single reported job took 3.3 s. Training duration includes prediction from the individual models. The adapter's prediction timer measures only the final weighted sum and class choice. The three alternatives share all three fitted models here. A single model would cost less at deployment. Setup, dependency installation and later ablations are separate.
