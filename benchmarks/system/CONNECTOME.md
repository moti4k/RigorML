# Which teacher matters for a streaming GRU?

[Reference graphs](../campaign/connectome-references.json) · [Measured panels](connectome-c113.json) · [Reproduction](connectome_panel.py) · [Paired scoring](connectome_grade.py) · [General protocol](REFLECT.md)

## Read the connections in the graph

The competition restricts what can be observed at prediction time. During fitting an offline teacher may see later events in a labelled training sequence. Only its causal student is evaluated. This distinction disappears if a knowledge base indexes both approaches as “distillation”.

```mermaid
flowchart LR
    H["Previous ten rows"] --> P["Past-only teacher"]
    F["Next ten rows inside fit"] --> B["Privileged teacher"]
    P --> LP["Mixed training labels P"]
    B --> LB["Mixed training labels B"]
    LP --> SP["Streaming GRU P"]
    LB --> SB["Streaming GRU B"]
    X["Current and past rows"] --> SP
    X --> SB
    SP --> V["Same held sequences"]
    SB --> V
```

The [49th-place code](https://github.com/sunghyunjun/alpha-connectome-solution/blob/37dfebec7be735d48b49fc8dad63295b2ea12aa5/scripts/train.py#L158-L184) supplied the specific look-ahead mechanism. The [58th-place report](https://github.com/ayushcoder894/wunder-alfa-connectome-writeup#readme) discusses cross-fitting teachers and giving later, scored training observations extra weight. The [67th-place report](https://github.com/omkaranu04/wundernn_hackathon_2026) describes students from different teacher horizons. The [summary of leading teams](https://github.com/kbudhapu/wunder-connectome-writeup/blob/main/technical.md#L317-L335) is secondhand for first and tenth. Our 13 graphs contain 11 direct team records and two secondary leads. Eight of the top ten have no qualifying method graph in this set. A placement is not evidence that a specific block caused the result.

The broader principle is [learning with privileged information](https://arxiv.org/abs/1511.03643). [Cross-fitting work on distillation](https://arxiv.org/abs/2104.09732) motivates asking which examples each teacher has seen. Here the original student labels are in-sample within fit, and the later-period labels come from disjoint groups. We did not reproduce a winning entry or its training budget.

## Pilot on two previously explored development folds

Each outer fit uses 192 train and 64 labelled validation sequences. Each held fold uses 192 different validation and 96 train sequences. Sampling balances three input regimes. A sequence and its duplicate component cannot be on both sides of the same fold. Two seeds, 113 and 419, use identical order and model width across matched comparisons. Training uses 480 updates per fit, three epochs, 1,000-row truncation and 20,000 observations per sequence. Warm-up and the last ten positions carry zero training loss for all arms. All mandatory rows, including the tail, are evaluated.

Teachers receive raw inputs plus a single offset and the mean of ten previous or subsequent frames. Students mix 40% clipped true target with 60% clipped teacher output, weighted by the absolute clipped true target. The deployment GRU receives the original 112 components. The score-weighted control uses four times the usual loss weight on known marked rows inside fit only. The contrast control adds 0.25 times the difference between trailing means of four and 64 rows. This transfers the idea of [center and surround contrast](https://pmc.ncbi.nlm.nih.gov/articles/PMC9512824/) from space to time, with no claim of biological equivalence.

| Student input or supervision | Scored valid ↑ | All valid ↑ | Unscored valid ↑ | All held train ↑ |
| --- | ---: | ---: | ---: | ---: |
| Raw GRU | 0.60870 | 0.43616 | 0.40502 | 0.34880 |
| Past teacher | 0.60437 | 0.43452 | 0.40403 | 0.34516 |
| Privileged teacher | **0.62210** | 0.44096 | 0.40746 | **0.35810** |
| Known scored emphasis | 0.62051 | 0.44129 | 0.40817 | 0.35370 |
| Temporal contrast | 0.61685 | **0.44197** | **0.41009** | 0.35671 |

The primary contrast is **+0.01772 WP** against the past-only teacher, paired sequence interval **[+0.01575, +0.01965]**. Against direct training the difference is +0.01339. Both target components improved. A change to the grading population changes the ordering. The held valid set includes 714,743 scored rows out of 7,641,984 mandatory rows. Averaging the predictions before clipping matters. The grader pools additive moments before computing one weighted correlation per target. The maximum absolute difference against the official scorer on the three core scored models was below 4 × 10⁻¹⁵.

## Separate adaptation study

[Matched adaptation](connectome_adapt.py) starts each branch at the same raw checkpoint. Adapt once for 60 steps on 96 later-period fit sequences disjoint from the initial teacher and student examples. Emphasize known scored rows by ten in all three adapted arms. The truth-only model scored 0.62052, the past teacher 0.61395 and the privileged teacher 0.62166. Compared with past labels, the gain was 0.00771. Compared with truth alone it was just 0.00114. Most of the gain relative to the frozen control is already present with labelled adaptation. The isolated contribution of extra steps versus a different period remains unknown.

## Can the two best ingredients be combined?

The [second study](connectome_confirmation.py) reserved **300 additional validation components** after the pilot. Neither of the two outer fits, any adaptation set nor the first evaluation panel contained these components. The same historical dataset had been explored before this work. The intervention changes one switch on the privileged student, increasing marked fit-row weights fourfold. There is no mask available to the streaming model.

| Method | Fold 0 | Fold 1 | Global WP on 574,917 marked rows |
| --- | ---: | ---: | ---: |
| Raw GRU | 0.63151 | 0.60955 | 0.62049 |
| Past teacher | 0.62541 | 0.60577 | 0.61552 |
| Contrast features | 0.63955 | 0.61968 | 0.62965 |
| Increased fit weight | 0.64362 | 0.62424 | 0.63415 |
| Privileged teacher | 0.64339 | 0.62883 | 0.63642 |
| Equal mean of the two preceding predictions | 0.64435 | 0.62734 | 0.63610 |
| **Privileged teacher with increased fit weight** | **0.64884** | **0.63524** | **0.64241** |

The primary gain over the privileged teacher alone was **+0.00599**, with a 95% paired sequence interval of **[+0.00539, +0.00663]**. All four fold-by-seed comparisons were positive. Averaging the separate forecasts gave −0.00031 [−0.00103, +0.00037]. This difference is unresolved. The teacher-direction result repeated at +0.02090. The center-surround inspired contrast also repeated at +0.00916 against raw. These are small-model results conditional on the fitted checkpoints and the sampled population. The original deployed system was trained on a much larger set. No improvement over its public score can be inferred.

The useful lesson is to test where two mechanisms interact. Changing which labels a model learns from and changing the importance of those labels can alter the same training gradient. A forecast blend cannot in general reproduce that update. Carry this forward as a hypothesis about selective evaluation and noisy targets. A single contest cannot establish a universal weighting rule.

The [finalist audit and paired follow-up](auto/retrospective/README.md) compare joint training directly with averaging on these same components.

## Reproduce with authorized local files

Use the original data, a compatible sequence manifest, Torch, NumPy and PyArrow. Keep data, teacher weights and splits local. The manifest must include source, row group, sequence ID, fold, regime and component. For `--check-official` put only the trusted starter pack on the import path. The default experiment uses a single CUDA device. CPU grading is separate.

```bash
python -m benchmarks.system.connectome_panel "$RUN/panel" "$DATA" "$MANIFEST"
python -m benchmarks.system.connectome_grade "$RUN/panel" "$RUN/graded.json" --check-official
python -m benchmarks.system.connectome_adapt "$RUN/adapt" "$RUN/panel" "$DATA" "$MANIFEST"
python -m benchmarks.system.connectome_pairs "$RUN/panel" "$RUN/units"
python -m benchmarks.system.connectome_pairs "$RUN/panel" "$RUN/units" --adapted "$RUN/adapt"
python -m benchmarks.system.connectome_export "$RUN" "$DATA" "$RUN/research"
python -m benchmarks.system.connectome_confirmation "$RUN" "$DATA" "$MANIFEST"
python -m benchmarks.system.connectome_export "$RUN" "$DATA" "$RUN/joint" --confirmed
python -m benchmarks.system.connectome_summary "$RUN" "$RUN/summary.json"
```

Each research archive contains two seed models for fold zero. The joint export requires a positive lower bound and a gain in every reported fold and seed comparison against the privileged student. The pooled score uses models from two different outer fits. Each archive passed 60,000 ordered CPU calls across two distinct sequences and a repeated first sequence, including warm-up and state reset. This is a parity test only. There was no complete platform replay or leaderboard submission.
