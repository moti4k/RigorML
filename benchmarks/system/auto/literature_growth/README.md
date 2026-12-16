# Does more literature give better leads?

[First protocol](PLAN.md) · [Results and ranks](results.json) · [Second protocol](CONFIRM.md) · [Independent results](validation.json) · [Volume manifest](coverage.json)

**Search both lists when terms are hard to find.** In eight additional collections the core found 144 hidden terms in the first ten suggestions, the larger collection 152 and rank fusion 176. Fusion lost ground in learning theory and clinical ML. It missed the registered limit on harm. The default local search stays on the core.

## Use it

```bash
python -m rigorml auto frontier "limit order book imbalance" --wide --limit 4
python -m rigorml auto frontier "hyperparameter transfer" --wide --pivot v130/horvath21a
```

Read `direct` and `adjacent` separately. The second list uses related terms. With `--wide` the direct and adjacent results use both collections. The field `core_suggestions` keeps vocabulary from the smaller bank for comparison. The field `combined_suggestions` sums 1/(10 + rank) over both full suggestion lists, then displays ten terms. This changes suggested queries only. You can always follow a paper or a new direction outside these lists.

For a separate online investigation, pass a public phrase with `--public-topic`. Only approved public terms should leave the machine. The public search keeps the core results, adds a separate `proceedings.expanded` block and marks repeated Crossref titles by zero-based positions in `repeated_title_groups`. Compare authors, versions and datasets before treating similar results as independent evidence. If the supplement fails, the core list is still available. Omit `--history` for blind work and keep solution materials sealed until the attempt is frozen.

### Three examples of checking a lead

| Source and reading depth | Testable idea | What could defeat it |
| --- | --- | --- |
| [Horváth et al.](https://proceedings.mlr.press/v130/horvath21a/horvath21a.pdf), method and experiments | Let the complexity of the transferred surrogate depend on observations for the current task. Compare against a model fitted only on this task, with the same warm-start budget. | A surrogate can reward its own modeling assumptions. Check the winning choices against fresh real fits, especially early in a run. |
| [Pfisterer et al.](https://proceedings.mlr.press/v188/pfisterer22a/pfisterer22a.pdf), evaluation and limitations | Measure performance at several budget fractions. Use cheap replays to test search policies. Repeat the choice under noisy costs. | A surrogate can erase training variation. An advantage that disappears with real costs and splits is a replay result only. |
| [Maran and Restelli](https://proceedings.mlr.press/v336/maran26a.html), abstract and assumptions only | Before modeling passive execution, specify which information is observable if a trade does not take place. Test a censored alternative. | The paper assumes informative feedback under no trade. Our [historical quote experiment](../move_gate/README.md) cannot recover trader valuations or counterfactual fills. No result from that theorem is claimed here. |

## Coverage

The existing 17-volume index has 10,448 [PMLR](https://proceedings.mlr.press/) records. The additional index has 20,785 publisher IDs from 119 volumes. There are **31,233 records in 136 volumes** and 31,224 distinct normalized term sets. A repeated term set is insufficient to identify a duplicate study. We excluded [volume 229](https://proceedings.mlr.press/v229/) because its listing repeated an identifier. The collection includes competition tracks, medical imaging, AutoML, causal learning, control, graphs, general ML, theory and uncertainty. These are normalized title terms and links. Full-text evidence and independent experiments require separate review.

## Two tests

Hide one eligible term per sampled title and rank up to ten replacements. Match the exact query and hidden word across all three methods. Remove exact matching term sets from the candidate rankings. Use support of at least five in the core for both the masked word and at least two other terms. This favors vocabulary already present in the smaller index. New specialist terms outside it cannot earn credit. The hash determines both the sample and the hidden term. We measured recall at ten and mean reciprocal rank with misses scored as zero.

| First collection | Eligible / sampled | Core hits | Larger hits | Fused hits |
| --- | ---: | ---: | ---: | ---: |
| [AISTATS](https://proceedings.mlr.press/v300/) | 289 / 300 | 52 | 49 | 56 |
| [ICML](https://proceedings.mlr.press/v306/) | 291 / 300 | 54 | 50 | 58 |
| [COLT](https://proceedings.mlr.press/v336/) | 186 / 196 | 39 | 31 | 46 |
| [MLHC](https://proceedings.mlr.press/v340/) | 70 / 74 | 11 | 14 | 16 |
| **First test** | **836 / 870** | **156** | **144** | **176** |

All four collections were removed from the larger search bank before fitting term statistics. Fusion qualified for a second check. For that check we restored the full bank and sampled eight other collections absent from both libraries.

| Additional collection | Eligible / sampled | Core hits | Larger hits | Fused hits |
| --- | ---: | ---: | ---: | ---: |
| [Imaging](https://proceedings.mlr.press/v172/) | 92 / 98 | 15 | 15 | 22 |
| [Theory](https://proceedings.mlr.press/v195/) | 164 / 169 | 44 | 35 | 42 |
| [Health inference](https://proceedings.mlr.press/v209/) | 30 / 34 | 5 | 6 | 5 |
| [Control](https://proceedings.mlr.press/v211/) | 109 / 114 | 15 | 21 | 24 |
| [Causality](https://proceedings.mlr.press/v213/) | 35 / 39 | 5 | 5 | 6 |
| [Uncertainty](https://proceedings.mlr.press/v216/) | 232 / 243 | 42 | 43 | 51 |
| [Clinical ML](https://proceedings.mlr.press/v219/) | 47 / 48 | 7 | 6 | 6 |
| [ACML](https://proceedings.mlr.press/v222/) | 106 / 113 | 11 | 21 | 20 |
| **Second test** | **815 / 858** | **144** | **152** | **176** |

Mean reciprocal rank was 0.1108 for the core, 0.1250 for the larger bank and 0.1238 for fusion. The worst recall loss for fusion was one hit in 47 queries, or 2.13 percentage points. The permitted loss was one point. This is a vocabulary test on English titles. Later publications were searchable in the second test. No evidence of better model accuracy, claim verification or investment returns follows from these numbers.

## Reproduce

Use the checkout and Python standard library. The rebuild reads public publisher pages and checks their digests. The first test runs offline. The second needs [eight pinned listings](independent.json) and uses the cache on repeat. Timing varies. The two local evaluations reproduced all 1,651 rank triples.

```bash
python -m benchmarks.system.auto.literature_growth.build cache
python -m benchmarks.system.auto.literature_growth.study
python -m benchmarks.system.auto.literature_growth.confirm cache
```

If a listing changes, inspect the revision before building another snapshot. Preserve the earlier evidence and rerun comparisons on the same queries.
