# Does RigorML improve a strong first answer?

[Run Lab](LAB.md) · [Task sources](PILOT-SOURCES.md) · [First and revised programs](lab-entries.json) · [All scores](lab-results.json) · [External exams](LAB-EXAMS.md)

**14 December 2026 · 12 public datasets · 13,719 rows · 3 seeds.** With confirmation required, Lab improved on two original Codex solutions and kept the other ten. Allowing uncertain alternatives produced five improvements and three regressions. Codex also got a separate chance to revise its own program. After that revision Lab's conservative policy improved only one task.

The experiment asks whether extra search can improve an existing agent program. Lab starts with that program and spends more compute. It does not measure a general advantage over a fully interactive agent at equal cost.

## Decision quality

Counts are by task, after averaging the signed change over available seeds. Positive means better under that task's metric. No score averages across unrelated metrics. The last column is a two-sided sign test over tasks excluding ties. These small, overlapping comparisons are exploratory.

| Challenger | Reference | Seeds | Wins | Ties | Losses | Sign test p |
|---|---|---:|---:|---:|---:|---:|
| Initial Lab with additive control | Archived recipe menu, development winner | 3 | 6 | 4 | 2 | .289 |
| Initial Lab with Codex control | First Codex program | 3 | 5 | 5 | 2 | .453 |
| Lab, contest | First Codex program | 3 | 5 | 4 | 3 | .727 |
| Lab, production | First Codex program | 3 | 2 | 10 | 0 | .500 |
| Lab, contest | Codex after a revision opportunity | 1 | 3 | 7 | 2 | 1.000 |
| Lab, production | Codex after a revision opportunity | 1 | 1 | 11 | 0 | 1.000 |
| Static specialist | Auto with no approved history | 3 | 0 | 12 | 0 | 1.000 |

The production improvements were effluent RMSE **12.8242 → 12.0318** and motor RMSE **0.02855 → 0.01767**. The second means include one retained original. For the revised comparison only effluent improved. No retained original earned a win. In contest mode Lab beat the first entry on effluent, fruit, motor, requests and sounds. It lost on printing, rooms and temperature.

Across the 36 original task-seed panels, contest recorded 12 wins, 16 ties and eight losses. All eight losses came from the 15 choices with inconclusive confirmation. Production recorded five wins and 31 ties. Confirmation excluded some improvements too. On temperature there were only three time blocks for confirmation. On hulls there were four designs. Neither supports the default eight-unit requirement.

Production was a predefined rule, run separately after inspecting contest outcomes on the **same tasks**. The limited evidence does not establish that it prevents future regressions. Static routing changed three proposal sets in 36 comparisons, with no change in final scores. The auto selector lacked approved history and used general. This leaves the value of a trained selector unresolved.

## Per-task audit

The first five score columns use seeds 42, 112 and 1121. The final two use **seed 42 only**. Compare within each pair. The two Lab columns next to Codex report contest decisions. Accuracy goes up. Log loss and RMSE go down. Values are rounded for display.

| Task | Metric | Additive | Archived menu | Initial Lab | Codex first | Lab | Codex revised | Lab after revision |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| abstracts | log_loss | 0.317836 | 0.297434 | 0.297434 | 0.249229 | 0.249229 | 0.273018 | 0.273018 |
| effluent | rmse | 13.1937 | 13.7888 | 12.0318 | 12.8242 | 12.0318 | 12.1051 | 12.0318 |
| fruit | log_loss | 0.412939 | 0.412939 | 0.380435 | 0.373296 | 0.368443 | 0.325385 | 0.328351 |
| glyphs | accuracy | 0.917085 | 0.926298 | 0.952261 | 0.979899 | 0.979899 | 0.982412 | 0.982412 |
| hulls | rmse | 8.75784 | 1.67163 | 1.67163 | 1.14758 | 1.14758 | 1.22566 | 1.22566 |
| motor | rmse | 0.0619835 | 0.020107 | 0.020107 | 0.0285543 | 0.0181544 | 0.0111945 | 0.0111945 |
| posts | rmse | 19250.5 | 19250.5 | 19334.2 | 19174.7 | 19174.7 | 20964.2 | 20964.2 |
| printing | log_loss | 0.679974 | 0.529836 | 0.541342 | 0.533413 | 0.537149 | 0.519995 | 0.506654 |
| requests | accuracy | 0.957333 | 0.973333 | 0.978667 | 0.974667 | 0.976 | 0.988 | 0.988 |
| rooms | accuracy | 0.98 | 0.984 | 0.984667 | 0.985333 | 0.984 | 0.982 | 0.982 |
| sounds | accuracy | 0.71695 | 0.748536 | 0.756207 | 0.741688 | 0.783404 | 0.799636 | 0.785064 |
| temperature | rmse | 2.00248 | 1.77509 | 1.77509 | 1.67647 | 1.77509 | 1.57865 | 1.55679 |

[Archived comparison](lab-legacy.json) · [Initial code](https://github.com/moti4k/RigorML/tree/653e18f) · [Main comparison](https://github.com/moti4k/RigorML/tree/a5b27d5) · [Aggregation and checks](lab_report.py)

### What the agent could see

- The [registry](pilot-sources.json) contains seven classifications and five regressions, including grouped, chronological, text and flattened image cases. The curator inspected the data before registration. Dataset names and evaluation labels were withheld from proposal prompts. Training data may be recognizable to a pretrained model. Public tasks are now familiar to the project.
- Twelve clean Codex sessions using `gpt-6.3-astra` generated standalone [first entries](lab_codex.py) from a brief, metric and schema. Tools, external search and prior interaction history were unavailable. The same script per task was fit at each seed. Twelve new sessions saw the prior program and development feedback for seed 42. A development comparison retained four originals and selected eight revisions. Confirmation and audit outcomes stayed outside the revision prompt.
- The [published programs](lab-entries.json) include digests and usage receipts. They were reviewed before isolated training. Summed request times were 739.8 seconds for the first entries and 997.8 seconds for revisions. Concurrent requests make these different from wall time. Lab used local deterministic A and B proposals for the main panels. The hosted role study below is separate.
- Inputs and fold hashes match across each comparison. The worker fits on development folds and the full development set. The supervisor scores pooled out-of-fold predictions, freezes the choice, checks one finalist on confirmation and grades on reserved rows. Seeds share data. Repeating seeds on the same chronological windows provides no new time periods.
- The previous [Challenge menu](PILOT-SOURCES.md) consumed 480 top-level fits. Its development winner is a fixed comparator drawn from compatible recipes. The seven main Lab panels include 204 task-seed runs and 3,264 top-level fit calls, including control refits. Internal grids, one-vs-rest heads, agent inference, replay and the separate preparation of controls are additional work. These are repeated experiments on twelve datasets.
- Linux CPU workers ran on the remote PC with one thread per numerical library and separate worker processes. The pilot used scikit-learn 1.7.2, pandas 2.3.3, NumPy 2.2.6 and PyArrow 19.0.1. The main release receipts preserve implementation digests. Versions with later additions get their own comparisons.

## What did the knowledge base change?

[Branch receipts](lab-ablation.json) · [Matched checker](lab_ablation.py) · [Tested revision](https://github.com/moti4k/RigorML/tree/f307d22)

Four runs of 36 task-seed combinations each used the same first Codex program, three development folds, a cap of 16 fits, the same splits and the contest rule. With only one branch, its unused slot becomes an adaptive attempt. This isolates an allocation decision. Each row gives the outcome for the named **left-hand variant**. All 144 runs completed, consuming 2,304 fits.

| Left-hand variant | Comparator | Wins | Ties | Losses |
|---|---|---:|---:|---:|
| A alone, then adaptive attempts | Codex first | 6 | 4 | 2 |
| B alone, then adaptive attempts | Codex first | 5 | 4 | 3 |
| Both | A alone | 1 | 6 | 5 |
| Both | B alone | 3 | 8 | 1 |
| Both | Both with retrieval disabled | 0 | 12 | 0 |

**The first retrieval integration had no measurable effect.** Disabling it changed zero tested pools and zero audit scores in 36 pairs. Inspection showed that the retrieved items often had no matching executable recipe or lacked a required capability. The original controller then used its built-in ordering. In contrast, reserving a slot for B changed 26 of 36 model pools compared with A alone. For this budget the extra adaptive test was frequently useful. Keep A alone as a comparator in future studies.

A setup attempt failed after the 36 controls when a temporary environment lacked the tokenizer's `regex` dependency. Those 144 additional fit calls are excluded from paired scores. After restoring the dependency the study restarted. Lab now checks the tokenizer before charging the control. Search-free variants skip the library. Their [snapshot check](lab_ablation.py) requires identical code and packages while accounting for the intentionally absent catalogue.

### Turning sources into estimators

[Transfer receipts](lab-bridge.json) · [Implementation](../../ml_system/lab_transfer.py) · [Checker](lab_bridge.py) · [Tested revision](https://github.com/moti4k/RigorML/tree/cc62835)

This follow-up was designed after observing the null retrieval result. Two more panels ran with 36 combinations each and the same 16-fit cap, consuming 1,152 fits. Only B could gain an extra option, and only from a retrieved compatible source. A's choice and the control stayed identical across all pairs. The new reference reproduced the earlier scores. The extra option replaces a trial within the fixed budget.

| Source-backed mechanism | B choices changed | Main observation |
|---|---:|---|
| Independent Gaussian field likelihoods by class | 12 | Fruit and rooms improved. Sounds declined. Glyphs tied. |
| One-vs-rest binary word log-count ratios | 6 | Both text task scores were unchanged. |
| Radial kernel ridge on scaled numeric columns | 12 | Effluent and motor declined. Hulls and temperature tied. |

Two tasks had no applicable transfer. Overall **30 of 36 proposals changed** across ten tasks. Nine panel scores changed. The new policy won on two tasks, tied seven and lost three against the default. Against the original Codex entry it won four, tied five and lost three. The effect includes the changed downstream allocation and ensembles. On fruit the selected combination did not even contain the transferred model. The study cannot attribute a score change to one estimator alone. Use `--transfer` for controlled experiments. It remains optional.

The [text study](https://aclanthology.org/P12-2018/) motivated fit-only log ratios. Lab uses a logistic classifier and [one-vs-rest decomposition](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). The class-conditional card inspired an adaptation to [Gaussian naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html). [Kernel ridge](https://scikit-learn.org/stable/modules/kernel_ridge.html) is limited to small numeric regressions. See each proposal's link and caution before transferring these choices.

## Can a different model rescue a stalled search?

On the grouped hulls task at seed 42, [two live proposals](lab-delegation.json) were run with Astra in both roles and with Astra in A and Sol in B. Both configurations chose the same spline recipe twice. Deduplication freed an adaptive trial. Both ended at RMSE 2.15252 against the weak additive control at 9.10883. Early Sol calls produced invalid reference identifiers. Constraining the response schema to available IDs resolved the issue.

In a separate authored-code trial, A proposed speed splines with geometry interactions. B proposed a speed-conditioned geometry kernel. The baseline was now the much stronger Codex first program. The selected combination scored **1.22751** RMSE against **1.22566** for the control. This was an uncertain contest decision and a small loss.

A [fresh-context follow-up](lab-rescue.json) gave a separate Astra session the development scores and untried options. It picked the same local kernel model as the deterministic coordinator. No alternative beat the original on pooled development predictions. The control was retained at **1.22566**. This verifies the handoff on one familiar case. It supplies no basis for a universal hierarchy of model names.

## What could the system learn?

The [additional five-source test](LAB-WAVE.md) checked a coordination update on 5,509 new rows, two seeds per task. It won twice, tied once and lost twice. The interval included zero. A shifted field in one public CSV triggered the class check. After a registered source correction, unchanged work was reused and automatic promotion was disabled.

The [four-round replay](lab-replay.json) used four development tasks and two separate evaluation tasks per round, with 320 charged fits. Changing retrieved lessons, specialist preferences, allocation and the next proposal rule each returned zero mean gain. Two families per round were insufficient for promotion. Replays always disable promotion.

A [purposefully favorable simulation](lab-canary.json) exercised a specialist update on five generated response functions, with one unchanged outside case. The temporary registry accepted the candidate and then restored the original version. This tested the software path. **No real-data policy was promoted.** Further release claims need fresh families with documented provenance.

The [retrieval pilot](SEMANTIC.md#neural-search-and-source-inspection) is a separate navigation test. The [MLE-bench replay](LAB-EXAMS.md) covered one previously exposed task and earned zero medals in three attempts. There is no new official score for a full external suite.

## Verify or repeat

```bash
python -m unittest benchmarks.system.tests.test_lab benchmarks.system.tests.test_lab_evidence \
  benchmarks.system.tests.test_lab_bridge
```

This checks entry hashes, aggregate comparisons, matching controls, branch isolation, support for exclusions, serving and tamper detection. Reproducing model fits needs the original [source files](PILOT-SOURCES.md). For new experiments use an empty output directory per condition.

```bash
python -m benchmarks.system.lab_panel "$data" "$output" --entries "$reviewed_programs" \
  --jobs 4 --route auto --purpose contest --seeds 42 112 1121
```

The reviewed directory holds `TASK/entry.py` and `TASK/receipt.json` for each case. The [entry file](lab-entries.json) stores their contents under `raw-codex`. Review the scripts before use. To repeat the comparisons, keep the same reviewed programs and change only `--branches a`, `--branches b`, `--no-retrieval` or `--transfer` in separate directories. Preserve the private audit artifacts locally. A new task family is needed for evidence of transfer beyond this study.
