# A timestamp that belongs to a snapshot

[Study design](MARKETS.md) · [Brier scores](market-results.json) · [Exploratory follow-up](UPDATES.md) · [Update replay](updates.json) · [Clock distribution](clocks.json)

**Measure the freshness of the baseline before asking for another feed.** In this archive all 41,591,670 order book updates repeat their parent snapshot's collection time. An event-level arrival time cannot be recovered from this field. The trade file behaves differently.

## What was measured

[Marketlens, Polymarket BTC five-minute order books, June 15, 2026](https://doi.org/10.5281/zenodo.21933084), version 21933084, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived comparisons use 288 resolved contracts, one forecast halfway through each. This study covers a single day. It uses no strategy returns, orders, capital or P&L.

The data dictionary describes collection time as receipt. A [full scan of updates](delta-report.json) found 41,399,814 receipts earlier than their platform timestamps, 1,053 equal and 190,803 later. The median difference is −23,324 ms. Joining each record to its snapshot on `snapshot_id` matches the stored collection clock exactly in every case. The [680,994 trade records](trade-report.json) all have positive differences with a median of 37 ms. Neither clock certifies a particular user's execution latency.

### Are recent trades useful?

The original control uses the most recent eligible full snapshot, about 20–24 seconds old at the median cutoff. The blend adds a ten-second volume-weighted trade price. The matched-time version stops trades at the snapshot's clock. Lower Brier scores are better. The control falls back to 0.5 on missing or invalid books. The same contracts remain in every comparison.

| UTC half | Contracts | Snapshot | Size adjustment | Blend at snapshot time | Blend with recent trades | Primary gain interval |
|---|---:|---:|---:|---:|---:|---:|
| First | 144 | 0.19224 | 0.19418 | 0.19067 | 0.17033 | 0.01496 to 0.02911 |
| Last | 144 | 0.18992 | 0.18981 | 0.18751 | 0.18206 | −0.00629 to 0.02068 |

The second interval crosses zero. The primary condition failed. Much of the apparent improvement disappears when matching the observation time. An equally current quote is a stronger control.

### What changes with more recent quotes?

This follow-up was proposed after seeing the first comparison. For each eligible snapshot we applied its linked changes up to the cutoff. The clock finding makes this an **event-time scenario**. At best the two-second buffer is an assumption. No claim of live availability is possible.

| UTC half | Original | Updated | Updated with recent trades | Valid updates at decision |
|---|---:|---:|---:|---:|
| First | 0.19224 | 0.15603 | 0.15846 | 119/144 contracts |
| Last | 0.18992 | 0.18343 | 0.18385 | 104/144 contracts |

Trades slightly worsened both point estimates against the updated quote. The replay retained the prior prediction in 65 cases, including 16 unavailable or invalid anchors, 47 locked or crossed books and two empty sides. Among 202 next snapshots outside reseeds, 153 complete books matched exactly. The next-snapshot check happened after scoring and did not filter forecasts. This archive alone cannot distinguish stale levels, missing removals and other ordering problems.

Before interpreting a trading signal, request sequence-checked updates with per-message local receipt times, clock synchronization and reconnect records, additional days covering quiet and stressed periods and actual order outcomes including unfilled orders. Replicate against synchronized quotes from another venue if the hypothesis specifically needs a lead. Postpone buying sentiment data until a public-event hypothesis survives a timing control.

## Reproduce

Use the [core environment](../../../../ml_system/requirements.txt) and a fresh local directory. Review the [original record](https://doi.org/10.5281/zenodo.21933084) before downloading. Data files occupy about 309 MB. The program checks the exact snapshot and writes aggregate results separately from row-level forecasts.

```bash
out=.rigorml-runs/market-clocks
raw="$out/raw"
mkdir -p "$raw"
for part in markets snapshots trades deltas; do
  curl -fsSL "https://zenodo.org/records/21933084/files/$part.parquet?download=1" -o "$raw/$part.parquet"
done
module=benchmarks.system.auto.acquisition
python -m rigorml auto clocks "$raw/deltas.parquet" --event platform_timestamp_ms --receipt collected_at_ms \
  --anchor "$raw/snapshots.parquet" --key snapshot_id --anchor-time collected_at_ms
python -m rigorml auto clocks "$raw/trades.parquet" --event platform_timestamp_ms --receipt collected_at_ms
python -m "$module.clocks" "$raw" "$out/clocks.json"
for run in markets updates; do
  ticket=$(python -m "$module.$run" freeze "$raw" "$out/$run")
  python -m "$module.$run" assess "$raw" "$out/$run" --expect "$ticket"
done
```

Keep the receipts independently. The [first evaluator](markets.py) reads settlement labels only at assessment. The [follow-up](updates.py) uses the same dates. Run the latter as a retrospective check only.
