# Do task-specific signals and deeper search help?

**Let validation retain the simple answer.** On six public regression tasks, comparing all nine alternatives reduced relative test RMSE by 0.95% on average against selecting among three controls. Forcing the deepest custom search raised RMSE by 0.19%. The comparison is exploratory and uses additional compute. It measures the entire decision rule. It cannot isolate a benefit from originality or establish superiority to another agent.

[Registered design](https://github.com/moti4k/RigorML/blob/fcf9402/benchmarks/system/auto/synthesis/PROTOCOL.md) · [Frozen choices](https://github.com/moti4k/RigorML/blob/bb0efe9/benchmarks/system/auto/synthesis/decisions.json) · [All test scores](results.json) · [Search and limits](../../../../DISCOVERY.md)

## Held-out results

Each entry is the mean over three folds of 100 × (1 − candidate RMSE / Simple RMSE). Positive means improvement. Average tasks equally. For a fixed policy, first select on that fold's validation split. Simple chooses a histogram booster, extremely randomized trees or their mean. Linear adds two linear corrections to that menu. Generic considers shared signals only. Short adds one composition round on both signal sets to Linear. Deep adds the outputs after three rounds. Forced uses the third-round custom proposal regardless of validation.

| Task | Linear | Generic | Short | Deep | Forced | Excluded rows in sensitivity test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Airfoil | 1.750 | 2.231 | 1.729 | 2.231 | 1.757 | 0 |
| Used cars | 1.810 | 0.407 | 1.810 | 1.810 | −0.586 | 23 |
| Concrete | 0 | 0 | 0 | 0 | −3.180 | 42 |
| Diamonds | 0.174 | 0.069 | 0.174 | 0.174 | −0.367 | 443 |
| Superconductivity | 0.420 | 1.243 | 1.011 | 1.278 | 1.219 | 7,451 |
| Wine | 0.278 | 0.308 | 0.200 | 0.200 | −0.009 | 1,575 |
| **Mean** | **0.739** | **0.710** | **0.821** | **0.949** | **−0.194** | **9,534** |

- Depth changed the result over Short on only two tasks. On cars the selected improvements came entirely from a linear correction. In concrete the larger menu kept Simple on every fold. On wine the lower-cost linear menu did better. The fixed custom linear arm alone averaged 0.876%. The comparison with that arm is exploratory.
- In one materials fold, the generator used signed model disagreement times tree dispersion, damped by dispersion itself and a material-specific coefficient of variation. In the other two, selected expressions used only shared signals. This is a lead for a new study. A causal explanation or scientific priority has not been established.
- The [code](study.py) ran the same common fits and used incremental search to replay the smaller menus. Summed process time on one Linux CPU was 48.180 s for the shared controls, plus 0.209 s for the corrections. This excludes imports, input parsing, validation selection, persistence, independent grading and the repeat run. The two searches considered 7,506 expressions before filtering. The reported gain has not been tested under identical total cost.
- Test inputs matching a training input were common on some tasks. Removing such test rows by a hash of all original predictors, without reselecting, gave a mean reduction of 1.067% for Deep. This check cannot exclude related entities or distribution shift. A second fit reproduced all 18 sets of prediction files, coefficients and choices. Across macOS and Linux graders the maximum absolute RMSE difference was below 2e−13.

## Provenance and reproduction

Use [OpenML suite 457](https://www.openml.org/api/v1/json/study/457) with the six exact [dataset and task IDs](inputs.json). The split is repeat 0 and all three outer folds. It differs from official TabArena reporting. Several families had prior exposure. For example, diamonds and wine match names in [TabRepo metadata](https://github.com/autogluon/tabarena/blob/3785b6f7a7853d992627cf97908081d54d908bd3/data/metadata/task_metadata_289.csv) despite different IDs. Do not treat this as a blind agent score.

Data credits as linked by the OpenML records are [Brooks, Pope and Marcolini, Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C), [paolocons, Fiat 500](https://www.kaggle.com/datasets/paolocons/another-fiat-500-dataset-1538-rows), [Yeh, Concrete Compressive Strength](https://doi.org/10.24432/C5PK67), [ggplot2, Diamonds](https://github.com/tidyverse/ggplot2/blob/main/data-raw/diamonds.csv), [Hamidieh, Superconductivity](https://doi.org/10.24432/C53P47) and [Cortez and colleagues, Wine Quality](https://doi.org/10.24432/C56S3T). The OpenML license fields in the manifest are metadata. Check applicable source terms before using any dataset. The repository includes no raw data or individual predictions.

Use Python 3.12 and the checkout dependencies on Linux. For each authorized task save the OpenML data description's `parquet_url` as `RAW/TASK.pq` and the task's split file as `RAW/TASK.arff` with TASK replaced by its number. The pinned files used the URL forms `https://data.openml.org/datasets/0004/DATASET/dataset_DATASET.pq` and `https://www.openml.org/api_splits/get/TASK/Task_TASK_splits.arff`. File changes require investigation and a new protocol.

```bash
run=$(mktemp -d)
python -m benchmarks.system.auto.synthesis.study RAW "$run/frozen" > "$run/log"
receipt=$(tail -1 "$run/log")
python -m benchmarks.system.auto.synthesis.grade RAW "$run/frozen" "$run/results.json" --expect "$receipt"
```

Record the receipt separately before grading. Durations change on a new run. Compare predictions and choices rather than whole receipts. The grader rechecks file digests and validation choices. It cannot prevent an operator with access to the full input from opening labels. The six tasks are now development evidence. No global setting changed.
