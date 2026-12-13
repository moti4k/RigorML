# External exam readiness

On 14 December 2026 the lab completed a new **retrospective Leaf Classification replay**. Three independent training runs produced distinct frozen exports. None earned a medal under the pinned MLE-bench v1 grader. This covers one previously studied competition. It gives no estimate for Lite, all 75 tasks, the full two-branch workflow or an unseen source family.

| Seed | Held multiclass log loss ↓ | Any Medal |
|---|---:|---|
| 41 | 0.04362 | No |
| 42 | 0.04797 | No |
| 43 | 0.04711 | No |

Across the three seeds, Any Medal for this task was **0% ± 0 percentage points SEM**. The identical binary outcomes give zero observed variation. They say little about future success rates. The [compact receipt](lab-leaf.json) records the release, resource contract, input hashes, fit receipts, exports, grader and board. Earlier [campaign measurements](../campaign/MLE-BENCH.md) remain separate.

The [Leaf adapter](lab_leaf.py) ran the [few-shot classifier](../../ml_system/fewshot.py) on 891 labeled public training rows and 99 public test inputs. Each seed used three folds, four mechanisms, out-of-fold calibration and refitting. Training ran sequentially on an AMD Ryzen 9 7950X with OpenBLAS, MKL and OpenMP thread counts set to one. The remote training data directory contained only the three public CSV files. No held answers or competitor code were supplied there. This was file separation without a separately attested operating-system sandbox. The independent grader ran on a different machine after all three submissions were frozen.

## Available materials

A read-only inventory of the project caches found four previously exposed Lite tasks with prepared public files. The [checker](lab_exams.py) matched the upstream public checksum lists and the corresponding board hashes for all four. It accessed private answers only when grading the frozen Leaf panel. A public checksum pass does not establish that every input is present or that a private grader can run.

| Competition | Public files covered by upstream MD5 | New grading in this audit |
|---|---|---|
| `leaf-classification` | Training, test and sample CSVs | Three frozen runs |
| `spooky-author-identification` | Training, test and sample CSVs | Unmeasured |
| `random-acts-of-pizza` | Training and test JSON, sample CSV | Unmeasured |
| `denoising-dirty-documents` | Sample CSV only. Image directories require separate validation. | Unmeasured |

The audit found no verified new untouched panel in the surveyed locations. Missing or unverified tasks remain unknown. No new terms were accepted and no new competition data were requested.

## Reproduce the local protocol

Use the [pinned v1 checkout](https://github.com/openai/mle-bench/tree/3f3a50b15ed3a7362562dd3153bae373dde8f4d5) and an already authorized prepared dataset. Run from the SuperML repository root with its Python dependencies. The grader additionally needs the upstream dependencies, including PyYAML, py7zr and tqdm. Use empty output paths. The first step checks the upstream revision, Lite split, public file digests and Git LFS leaderboard object without reading answers.

```bash
reference=/path/to/mle-bench
prepared=/path/to/leaf/prepared
board=/path/to/boards/leaf-classification.csv
panel=/path/to/fresh-leaf-panel
entries=/path/to/new-fit-outputs

python -m benchmarks.system.lab_exams check --task leaf-classification \
  --reference "$reference" --prepared "$prepared" --board "$board"
python -m benchmarks.system.lab_exams register "$panel" \
  --task leaf-classification --seeds 41 42 43 --release lab-prototype-1 \
  --budget '3 folds x 4 mechanisms + OOF calibration and refit'
```

Run each training job against the isolated public CSV directory on the fit machine. Keep answers, grader files, prior scores, prior predictions and archived solutions outside that environment. Preserve the three separate outputs and their `entry.json` receipts.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
public=/path/to/public-csv-only
entries=/path/to/new-fit-outputs
for seed in 41 42 43
do
  python -m benchmarks.system.lab_leaf "$public" "$entries/$seed" --seed "$seed"
done
```

After transferring the three output directories to the grading machine, copy each submission into its registered job directory. Freeze once, then grade once. `leaf-receipt` checks each entry's seed, model hash, public inputs and submission against the sealed panel. New run IDs and registration times will produce new receipt hashes.

```bash
for seed in 41 42 43
do
  cp "$entries/$seed/submission.csv" "$panel/runs/$seed/submission.csv"
done
python -m benchmarks.system.lab_exams freeze "$panel"
python -m benchmarks.system.lab_exams grade "$panel" \
  --reference "$reference" --prepared "$prepared" --board "$board"
python -m benchmarks.system.lab_exams leaf-receipt "$panel" \
  --entries "$entries" --public "$prepared/public" > "$panel/receipt.json"
python -m unittest benchmarks.system.tests.test_lab_exams
```

## Scoring and embargo

The [OpenAI benchmarking guidance](https://github.com/openai/mle-bench#benchmarking) recommends at least three seeds, 24 hours per task, 36 vCPUs, 440 GB RAM and one 24 GB A10. Its [Lite split](https://github.com/openai/mle-bench#lite-evaluation) contains 22 tasks. The full evaluation contains 75. This CPU replay uses a much smaller resource contract.

1. Register the task, release, resource budget and at least three distinct seeds before fitting. For a new exam, reserve an unexposed source family and exclude prior solutions, derived hints and test feedback from every branch and every seed. Do not mix earlier pilot scores into a new panel.
2. Keep the evaluator and private files inaccessible to fitting. The local checker refuses incomplete panels, shared files, stale exports and changed registrations. A manager can record a terminal failure in `failure.json` instead of a CSV using a `reason` of `timeout`, `run_error` or `no_submission`. A missing result remains unknown. File and run IDs alone cannot prove independent execution.
3. Seal the entire evaluation before exposing any grades. The command enforces this for all seeds of one competition. When running multiple competitions, keep every grader offline until every task panel has been frozen. The checker verifies the private checksum and calls the pinned [task grader and ranking functions](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/grade_helpers.py). Rejected submissions and documented run failures earn no medal. Unexpected grader failures halt reporting.
4. Use `summarize(tasks, seeds, records)` with the predeclared task list. For each seed compute 100 times the number of medal-earning tasks divided by the full task count. Average those percentages and report the sample standard deviation divided by the square root of the number of seeds. Missing grades suppress the aggregate. Keep the registered denominator fixed, even when a run fails.

## IOAI²

The [official 2026 review, section 3](https://ioai-official.org/wp-content/uploads/2026/09/IOAI%C2%B2-AI-Models-Track_updated.pdf) describes the actual competition. Six private Kaggle tasks each had a two-hour window and 15 or 20 scored submissions. Autonomous systems could work with tools, prior knowledge and internet access. Their submitted training code ran on a single offline T4 under task-specific restrictions. The jury reviewed traces and the evaluation used private inputs and custom graders. These final conditions supersede the earlier [participation FAQ](https://ioai-official.org/ai-models-track/) for replay design.

The [official public materials](https://github.com/IOAI-official/IOAI-2026/blob/main/README.md) include statements, figures and translations. The surveyed caches did not establish access to a complete equivalent of the private AI Models Track environment. There is no IOAI² score from this audit. A local exercise using published statements would need an explicitly separate metric and disclosure of prior exposure.
