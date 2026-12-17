# Evidence search and repeated comparisons

[User guide](../../../../SCOUT.md) · [Query results and simulations](diagnostics.json) · [Building experiment](energy.json)

## Reading coverage

The [earlier register](../../../campaign/SOLUTIONS.md) remains frozen. Scout adds 1,828 community leads with listed ranks from 11 to 250 and 533 notebook sources with 2,291 distinct within-source relationships. The combined view has 5,862 URLs and 987 contest identifiers, including educational contests. These are counts of materials. Multiple links can describe one solution, related contests may use different IDs and the older research index also contains some notebooks. No new verified top-ten positions are claimed.

The [builder](../../../campaign/transfer_sources.py) uses the [community directory](https://github.com/faridrashidi/kaggle-solutions/blob/32fd5cba5ea3e17802c56fd080f2b273b68f35c9/data/competitions.yml) under its [MIT notice](../../../campaign/solutions/NOTICE.txt). It reprocesses a local [Kaggle harvest](../../../campaign/RESEARCH-INDEX.md). Of 1,357 records, 2 were excluded, 20 were duplicates, 802 had no retained cross-method edge and 533 contributed paths. There were parsing issues in 57 sources, possibly overlapping these groups. An edge records the first retained site pair per relation and method pair. Both locators use cell and line numbers. Static references may miss dynamic dependencies, skipped cells and branches. The notebook text stays outside the repository. Verify rights before using third-party code.

To rebuild from the corresponding local harvest with PyYAML 6.0.3 use `python -m benchmarks.campaign.transfer_sources competitions.yml HARVEST NEW_FILE`. The output digest is pinned in [scout.py](../../../../ml_system/auto/scout.py). Verify the stored manifest hash and harvest version when comparing outputs.

Six Russian development queries were chosen before measuring their results, including the target family for each. The prior top five and the combined literal search both retrieved 0/6 expected families. Expanded terms retrieved 5/6. Bird audio retrieved related competitions but missed BirdCLEF in the first five. Query rules were developed with knowledge of these examples and an ambiguous expansion was removed during testing. The measured difference cannot establish general retrieval quality or an increase in ML scores. Run `python -m benchmarks.system.auto.scout.check`.

## Repeated looks

With 2,000 simulated paths per setting, 120 independent signs, one arm, zero margin and alpha 0.05, 63 paths crossed at least once under a fair coin. At a 60% win rate, 726 crossed. At 70%, 1,926 crossed. These are simulated detection frequencies. The exact nine-step two-arm test also enumerates every possible fair-sign path. [Tests](../../tests/test_scout_watch.py) cover interrupted and changed streams. [Lean 4.19.0](../../../../examples/research/Watch.lean) checks two integer inequalities only. Both report propext and Quot.sound. It does not certify the statistical assumptions, data, Python code or floating point operations.

## One ML decision

[Protocol](energy-protocol.md) · [Implementation](energy.py) · [Data and attribution](https://doi.org/10.24432/C51307)

A grouped study used 576 development rows, 192 audit rows and 40 fits. ExtraTrees won on development. Audit RMSE was 2.167 for that choice and 6.519 for the random forest. The envelope features combined with ridge lost on development but gave 1.901 on the held geometries. Switching to that score after grading would overstate selection quality. On geometry 9 even the reference beat the selected model. Future work should diagnose changes in geometry support before choosing the validation scheme. No agent or universal improvement claim follows from three held geometries.

```bash
python -m benchmarks.system.auto.scout.energy energy.zip choices.json
python -m benchmarks.system.auto.scout.energy energy.zip choices.json --expect RECEIPT
```

The training process reads the workbook but only converts development target cells. For stronger isolation keep audit labels with a separate evaluator. The digest guards against accidental prediction changes.

## Transfer limits

[Queue imbalance](https://arxiv.org/abs/1512.03492) motivates a feature, while [latency and liquidity provision](https://arxiv.org/abs/1511.04116) motivates testing other clocks. Neither establishes transfer to prediction markets. The [queue experiment](../../../../examples/research/queue_contrast.py) accepts local [quote panels](../../../../examples/research/quote_parts.py). It predicts a delayed midpoint change. A quote is not a fill. No trading data is included.

[AIDE](https://github.com/wecoai/aideml) motivates keeping several independent code branches. [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) motivates executable evaluation of generated algorithms. [Long-running agent design](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents) motivates explicit handoff between sessions. [The Ladder](https://arxiv.org/abs/1502.04585) describes adaptive holdout reuse. Watch follows a [bounded betting approach](https://arxiv.org/abs/2010.09686) for fresh observations. It cannot repair a reused leaderboard.

## What happens on another ten queries?

[Ten further prompts](questions.json) produced 5/10 hits in the first five results with the old explorer and 6/10 with Scout. After seeing misses, a manual reformulation using generic English mechanisms reached 9/10 but lost one energy query. The original English phrase “order book” also surfaced unrelated book titles. Treating the phrase as a unit fixed this example without changing the hit counts. Keep both searches available. These are exploratory checks by the developer, with known targets and permissive substring matching. They are unsuitable for ranking agents. [Outputs](rephrased.json) · [Reproduce](rephrase.py).

Run `python -m rigorml auto scout "building energy demand" --notes benchmarks/system/auto/scout/reading.json` for example notes across the two studies. This is a retrospective reading record. It does not measure how much a source improved the solver.
