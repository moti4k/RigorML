# Which quote was actually visible?

[Can a constant lag replace recorded receipts?](availability/README.md) · [Protocol](PROTOCOL.md) · [Per-file results](results.json) · [Evaluator](evaluate.py) · [Snapshot hashes](files.sha256) · [Earlier panel](../PROTOCOL.md)

We moved the original fixed imbalance rule to four later dates, 1 May, 1 June, 1 July and 1 August 2026. Each date contains BTCUSDT and ETHUSDT Binance perpetual futures. The [Tardis top-five snapshots](https://docs.tardis.dev/downloadable-csv-files) carry exchange and local timestamps. Use the latter as a proxy for a specific collector's view. Venue and collector clock synchronization, price impact and actual order fills remain unknown.

| Clock or action | Midpoint | After spread | After assumed fee | 750 ms delay |
| --- | ---: | ---: | ---: | ---: |
| Received by decision | +0.13789 | +0.12417 | −0.28748 | −0.32391 |
| Exchange timestamp alone | +0.13752 | +0.12381 | −0.28783 | −0.32422 |
| Signal ten seconds older | +0.00346 | −0.00965 | −0.40058 | −0.40125 |
| Opposite direction | −0.13789 | −0.15162 | −0.56327 | −0.52685 |
| No action | 0 | 0 | 0 | 0 |

All values are modeled basis points per common decision, including idle decisions. Each file has equal weight. Primary entry delay is 250 ms, exit five seconds later. The assumed charge is 0.5 bp for each leg. A separate 2 bp stress gave −1.52243 for the receipt-aware direction. These assumptions are illustrative, independent of anyone's fee tier.

Of 13,521,634 snapshots, the schedule created 69,112 decisions. At 3,614 of 65,582 instants with valid exchange history, the latest exchange observation had yet to arrive. The decisions differed at 233 of 65,500 instants with both histories. Requiring both delayed outcomes and quantities left 63,687 comparable instants. The receipt-aware rule acted 26,292 times there. A further 669 actions had no common comparison. Missing outcomes can be informative.

**Verdict.** The midpoint moved in the predicted direction on average on each file. The delayed-signal control lost most of that association. Arrival time changed some decisions but had little effect on this aggregate estimate. Under the assumed charges the rule lost on all eight files. This is a fixed historical quote diagnostic. It cannot establish whether a passive order would fill or what it would earn.

## Replay

From the checkout with the core dependencies installed, recompute the summary and verify the protocol and source files.

```bash
python -m benchmarks.system.auto.receipt.evaluate
```

For the full replay, review [the data provider's terms and download instructions](https://docs.tardis.dev/downloadable-csv-files). The first calendar day of each month is the sample. This command requests those eight public files without credentials. Supply the original files locally and omit `--download` to stay offline. The researcher needs about 250 MB for the compressed inputs, plus memory for a single file.

```bash
python -m benchmarks.system.auto.receipt.evaluate --download \
  --folder .rigorml-runs/receipt-data --output .rigorml-runs/new-receipt.json
```

The [reader](../../../../ml_system/auto/receipt_clock.py) expects complete snapshots ordered by both timestamps in integer microseconds. It rejects reversed clocks, uses capture order for ties and chooses a feature only after both clocks have reached its timestamp. The exchange-only comparison and price paths are diagnostics. Never use entry or exit availability as a feature.
