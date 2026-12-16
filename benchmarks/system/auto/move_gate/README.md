# Which order-book hypotheses survive costs?

[Plan](PLAN.md) · [Task card](../../../../examples/auto/market-moves.json) · [All session results](results.json) · [Symmetry follow-up](MIRROR.md) · [Custom forecasts](mirror.py)

**The locked choice was no action.** On four later files, every active rule lost after the stated fee. In particular, 13,043 matched queue signals looked positive at the midpoint. Crossing both spreads reduced the result and modeled fees changed its sign.

## A decision with ten competing explanations

A [published competition experiment](../retrospective/README.md#a-separate-implementation-worth-testing) reported that an auxiliary signal for changes helped a recurrent model. We tested a different implication using an exact identity for a fixed horizon. For midpoint change Y, its conditional mean equals the probability of nonzero change times the conditional signed size given a change. When that probability is zero the product is defined as zero. A zero endpoint can include reversals. Neither this indicator nor a final quote identifies the waiting time to the next tick.

The hurdle model estimates these two quantities separately. The constant gate uses the frequency in the training window. The split-sign control subtracts the two conditional means of positive and negative magnitudes, with zeros retained. The tree128 control spends the same nominal 128 boosting iterations on a single target. The two gate variants share a size fit. Iterations do not equate training time across losses. Of 16,854 usable fit labels, 15,209 were nonzero. The comparator with extra iterations matters because an additional component can simply add capacity.

### What happened after selection

One decision every ten seconds. Entry after 250 ms, exit five seconds later. Mean basis points per matched opportunity, including zero actions and equal weighting by file. Net assumes 0.5 bp per side. The two stress columns change delay to 750 ms or fee to 2 bp per side separately.

| Method | Matched actions | Mid | After spread | Net | Later | Higher fee |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No action | 0 | 0 | 0 | 0 | 0 | 0 |
| Queue | 13,043 | 0.112660 | 0.092814 | −0.310352 | −0.340684 | −1.519850 |
| 64 iterations | 75 | 0.000170 | 0.000053 | −0.002313 | −0.002381 | −0.009413 |
| 128 iterations | 220 | 0.002435 | 0.002095 | −0.004845 | −0.005811 | −0.025667 |
| Hurdle | 65 | 0.000472 | 0.000370 | −0.001711 | −0.001410 | −0.007956 |
| Constant gate | 55 | −0.000124 | −0.000209 | −0.001953 | −0.001407 | −0.007185 |
| Split sign | 95 | 0.000064 | −0.000080 | −0.003042 | −0.002991 | −0.011925 |

On the two earlier check files only one linear action produced a positive average, below the required 100 actions. No eligible method had a positive net result in both files. On the audit files, the hurdle lost less than all four tree controls on average. Its advantage over the constant gate came almost entirely from the last file. It beat abstention on **one of four** files. The [registered test](PLAN.md) failed.

The input comprised 6,316,757 snapshots from nine [pinned ETHUSDT files](../inputs.json) already used in the [depth study](../PROTOCOL.md). Of 32,705 scheduled audit opportunities, 301 lacked history and 117 lacked common measurement support. Quote size and future availability can select a biased subset. The archive uses event time. Receive timestamps, observed fills and market impact are unavailable. This is a retrospective quote simulation. It provides no live profit estimate. The next useful evidence would be later files with synchronized receipt timestamps, executions and the actual fee schedule.

Related research studies [one-tick direction](https://arxiv.org/abs/1512.03492), [price impact of order flow](https://arxiv.org/abs/1011.6402) and [time until a move](https://arxiv.org/abs/1202.6412). Their targets and clocks differ from our test. The separate public metadata query returned five Crossref records including two versions of one title, five proceedings leads and zero GitHub hits. The local review added four leads. None of those counts measures independent support.

## Write an alternative without changing the engine

[The worked example](mirror.py) uses a ridge model with cubic interactions of pressure, depth and recent flow. For each row x, let R exchange bid and ask direction, keeping spread and quote age fixed. We compared f(x), its odd component (f(x) − f(Rx))/2 and the remaining even component. All three use the same training design. This follow-up saw the original outcome.

All [32,404 predictions changed](identity.json) under the symmetry constraint. The maximum symmetry and reconstruction residual was 2.23 × 10⁻¹⁶ or less. **Zero decisions changed.** Raw and constrained rules both made seven matched actions and scored −0.000167 bp per clock. [The frozen comparison](mirror-lock.json) and [outcomes](mirror.json) show why prediction differences alone cannot establish decision value. This experiment used one training history. Compare it only to its own controls.

In Python pass `names=["flow", "my_rule"]` and `custom={"my_rule": fit}` to `market.freeze`. A factory receives a copy of fit features, the fit target in basis points and a seed. Return a callable taking one feature dictionary and producing one finite signed forecast in basis points. The built-in threshold and quote clock remain shared. This is an in-process extension for trusted code. Keep training external to the evaluator for untrusted candidates. Record data and source hashes, replay with `replay=True` and check the locked choice before grading. No executable imports from JSON cards are allowed.

## Reproduce

From the checkout use the environment and preparation commands in [the depth study](../README.md). To prepare just ETHUSDT in a new directory, run the following after reviewing the [dataset](https://huggingface.co/datasets/predict-quant/binance-future-orderbook/tree/b8590b83452d7a32fbb274ff7741b6db000b3984). Allow space for the raw and derived files.

```bash
python - <<'PY'
from pathlib import Path
from benchmarks.system.auto import books, panel
for item in books.FILES:
    if item["file"].startswith("ETHUSDT/"):
        books.prepare((Path("raw"), item, True))
panel.SYMBOLS = ["ETHUSDT"]
panel.prepare(Path("raw"), Path("prepared"))
PY
data=prepared/ETHUSDT.parquet
python -m rigorml auto unattended start study "$data" examples/auto/market-moves.json --wall 600 --reserve 300 --effort quality
python -m benchmarks.system.auto.move_gate.review study > local.json
python -m benchmarks.system.auto.move_gate.mirror "$data" custom > reflection-report.json
python -m benchmarks.system.auto.move_gate.reflection "$data"
```

Public metadata discovery is optional. We added `--public-topic "limit order book queue imbalance price changes"`. Only use terms suitable for disclosure. Keep original input bytes for the strict reflection check. The machine-readable files include aggregate session statistics, configuration hashes and receipts. Acquisition and reconstruction took 280 s elapsed. Two one-thread runs, one held before verification and one uninterrupted, produced identical action archives and numerical audits. The uninterrupted study took 26.2 s including 9.8 s of public search. The custom fit, replay and audit took 5.4 s, the identity check 3.3 s. Times depend on the machine and public endpoints.
