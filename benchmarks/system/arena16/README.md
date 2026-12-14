# What earned another trial?

[Run Arena](../ARENA.md) · [Interactive results](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-comparison.html) · [Main protocol](PROTOCOL.md) · [Six authored solutions](extra/PROTOCOL.md) · [Transfer experiment](transfer/PROTOCOL.md)

We evaluated 60 **small public-data tasks** in four separate stages. These are development studies. There is no common win rate across the stages, official competition ranking or evidence of trading returns.

| Stage | Tasks | Splits | Decision made before grading |
|---|---:|---:|---|
| Pilot | 12 | 23 | Debug the adapters and compare conservative with permissive selection. |
| Main check | 30 | 57 | Compare [frozen portfolios](https://github.com/moti4k/RigorML/commit/7c9744fd4d6a65f6f06f472972336b6938a1292c) on new sources. |
| Authored models | 6 | 6 | Let Codex write actual programs. [Freeze](https://github.com/moti4k/RigorML/commit/5f7718c) same-row refits. |
| Transfer | 12 | 22 | [Freeze](https://github.com/moti4k/RigorML/commit/e2f5087) one new operator per domain on further data. |

Use the [sources](sources.json), [extension](extension.json) and [transfer](transfer.json) manifests for exact URLs and hashes. Sources include [PMLB](https://epistasislab.github.io/pmlb/), the [time series classification archive](https://www.timeseriesclassification.com/), [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/), [MovieLens](https://grouplens.org/datasets/movielens/latest/), [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) and public text and image samples. Respect each provider's conditions. Input archives and raw examples are excluded from the release. Explicit sampling, simplification and target construction live in [data.py](data.py).

## Read the numbers

Each task counts once. Compute the symmetric change as `200 × (reference loss − candidate loss) / (reference loss + candidate loss)`, in points, then average the splits within a task. A difference of at most 0.5 points in either direction is a practical tie. The scale runs from −200 to +200. These points are different from ordinary relative percentages. For ratings use one minus NDCG@10 as loss. See the [full definitions](PROTOCOL.md).

### Main check

| Comparison | Wins / ties / losses | Mean points | Descriptive 95% interval |
|---|---:|---:|---:|
| Guarded vs strong starter | 6 / 24 / 0 | +3.36 | +0.56 to +7.97 |
| Guarded vs 1.5 Deep EDA selector | 18 / 7 / 4 | +22.19 | +12.30 to +32.63 |
| Guarded vs random order, three repeats | 4 / 23 / 3 | +1.31 | −0.41 to +4.06 |
| Guarded vs round robin | 3 / 27 / 0 | +2.38 | +0.001 to +6.79 |
| Guarded with history vs without | 0 / 28 / 2 | −0.60 | −1.69 to 0.00 |
| Open vs strong starter | 14 / 12 / 4 | +5.74 | +1.97 to +10.68 |
| Both check halves vs strong starter | 11 / 14 / 5 | +5.37 | +1.63 to +10.34 |
| Five-role council vs direct nomination | 3 / 25 / 2 | −1.03 | −6.13 to +2.97 |

The 1.5 row covers 29 tasks. It measures the previous guarded EDA selector with the corrected text field conversion. Ranking is outside that adapter. The comparison with the full older Lab appears separately below.

**Most predictions stayed put.** Guarded search changed the final predictions on nine of 57 splits. Twenty-three of 30 task scores did not move. The median gain was zero. One waveform, FordA, accounts for much of the mean. Its log loss went from 0.64858 to 0.34256 and from 0.63297 to 0.33125 on the two splits. Excluding FordA lowers the task mean to +1.33 points. Among the nine accepted changes, six included randomized trees, two used a frequency transform, and one included a residual interaction.

| Branch | Listed | Fitted | Changed check predictions | In selected outputs | Better / worse than parent on audit |
|---|---:|---:|---:|---:|---:|
| Residuals | 166 | 68 | 68 | 1 | 23 / 35 |
| Study operators | 114 | 87 | 87 | 8 | 53 / 32 |
| Analogies | 114 | 73 | 73 | 0 | 30 / 28 |

These are intervention counts, including repeats across splits. Beating the model used for a particular feature test can still leave the intervention behind the strongest starter. The study branch deploys registered operators with public references. General library retrieval was outside this comparison. The analogy branch was limited to a small transformation menu.

**Keep history observational by default.** Pilot memory affected order on 49 splits but changed only two final forecasts, both for the worse. At the same four-trial cap the mean advantage over a randomized ordering was uncertain. This result is a reason to require separate transfer evidence before activating a learned ranking policy.

**A council was more expensive.** The 30 tasks shared five batches. Direct nominations took five calls and 55.8 s in aggregate. The council used 25 calls and 293.2 s. The direct and council paths used 68,943 and 341,833 input tokens respectively, plus 1,014 and 5,303 output tokens. Before applying the common acceptance rule the council's proposals won 5, tied 14 and lost 11. Both modes used the logged-in CLI default with low effort. The archive records the requested model as `cli-default`. It cannot certify an immutable backend revision.

The CPU study charged median times of 0.36 s for starter selection and 0.62 s for the guarded policy from the shared prediction bank. The maximum charged time for any main comparison was under 67 s. Small menus finished early. We have no measured advantage for 20- or 60-minute runs. Compare [times and choices](confirm/freeze.json), [host receipts](confirm/agents.json), [scores](confirm/scores.json) and [the pilot](pilot/scores.json).

### Six independently authored solutions

The [six-task comparison](extra/PROTOCOL.md) grants Codex one schema-to-code attempt with high effort. Run Lab from v1.5.0 and the Arena council separately, then refit every locked recipe on the same first 80% of units. The systems have different freedom, tokens and hardware costs. Columns show held loss, lower is better.

| Task | Metric | Authored Codex | Lab 1.5 | Arena |
|---|---|---:|---:|---:|
| nikuradse_1 | RMSE | **0.00499** | 0.01534 | 0.00684 |
| 695_chatfield_4 | RMSE | 17.28258 | 15.08302 | **14.12207** |
| PhalangesOutlinesCorrect | Log loss | **0.30119** | 0.38870 | 0.38889 |
| MixedShapesRegularTrain | Log loss | **0.21067** | 0.32496 | 0.42631 |
| HandOutlines | Log loss | 0.23105 | 0.31742 | **0.22930** |
| UKDriverDeaths | RMSE | **181.49217** | 192.70015 | 200.16303 |

Arena beat independent Codex on two tasks and lost on four. Against Lab 1.5 the count was 3 / 1 / 2 with the practical tie band. The offline and council versions selected identical results. The protected variant retained the authored model in all six cases. It avoided four losses and missed two gains. See [sealed choices and costs](extra/matched.json) and [actual scores](extra/matched-scores.json). The entries used Gaussian processes, learned kernel alignment, filter responses and lag-based features. Their code is archived as inert text for review.

### What transferred after reading the entries?

The [second study](transfer/PROTOCOL.md) kept the original results intact and changed the last of five trials. A domain-specific candidate replaced one adaptive slot. On **12 further tasks**, guarded transfer won 6, tied 6 and lost 0 against the unmodified schedule. The [22 splits](transfer/scores.json) contain 10 improvements, one regression and 11 unchanged scores. The median task change was +6.60 points. The mean was +40.82 points, dominated by two smooth regression tasks, strogatz_glider1 and first_principles_supernovae_zg. Without them the mean was +14.15 points. This exclusion is a sensitivity check made after grading.

The portfolio missed an improvement on the second SyntheticControl split, where replacing the last trial removed a useful option and log loss rose from 0.2947 to 0.3257. A standalone specialist had **8 wins and 4 losses**, including a large loss on Plane. The chronological specialist failed to improve either tested series. Four Gaussian process fits issued convergence warnings. The [original records](transfer/freeze.json) retain the warnings. Keep this option explicit until a larger out-of-family comparison.

## Reproduce

After [environment setup](../../../README.md#run-a-real-experiment), these commands verify hashes, recompute summaries from stored scores and build the interactive explorer without downloading data or executing archived model code.

```bash
python -m benchmarks.system.arena16.summary
python -m benchmarks.system.arena16.followup
python -m benchmarks.release.arena /tmp/arena.html
python -m unittest -v benchmarks.system.tests.test_arena
```

For numerical reproduction, obtain the source archives under the exact local filenames in the manifests. Use a fresh output directory and keep it private. The main and transfer panels used Linux CPU workers with Python 3.11.15, NumPy 2.2.6, pandas 2.3.3 and sklearn 1.7.2. The authored comparison used the default macOS project environment. Host nominations can be replayed from the saved public summaries. Requesting new ones through `host.py` is optional, uses Codex and can change the decisions. Timing-dependent ordering may vary. Grade each new freeze with its own independently saved digest.

```bash
base=benchmarks/system/arena16
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.system.arena16.study freeze pilot raw work/pilot --agents "$base/pilot/agents.json"
python -m benchmarks.system.arena16.study freeze confirm raw work/confirm --agents "$base/confirm/agents.json" --pilot work/pilot/freeze.json
python -m benchmarks.system.arena16.transfer raw work/transfer
# Save each printed digest independently, then set PILOT, CONFIRM and TRANSFER.
python -m benchmarks.system.arena16.study grade pilot raw work/pilot --expect "$PILOT"
python -m benchmarks.system.arena16.study grade confirm raw work/confirm --expect "$CONFIRM"
python -m benchmarks.system.arena16.transfer raw work/transfer --grade "$TRANSFER"
```

The six-task extension uses `extension setup`, the v1.5.0 `lab_codex` generator and [legacy driver](legacy.py) in a separate clean checkout, then `extension arena` with the archived host decisions. The [refit driver](refits.py) takes SHA256s of manually reviewed local entries. It never trusts a hash as evidence that code is safe. Run only code you have reviewed in an appropriate environment. Individual prediction hashes bind the archived decisions to the numerical files used at grading. Local prediction arrays, task labels and training inputs stay outside this repository.
