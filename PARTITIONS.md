# Work with data larger than memory

Start on the machine that stores the data. Keep raw records, fitted models and detailed receipts there. Return small aggregates only when sharing is allowed.

| Question | Tool | Working set |
| --- | --- | --- |
| Did the source arrive in time? | [Arrival scan](examples/research/arrival_scan.py) | One Arrow batch and the file list |
| Which observation was available at each prediction? | [As-of join](ml_system/auto/asof.py) | Requested times × numeric fields plus one batch |
| How can a long transformation resume? | [Map files](ml_system/auto/shards.py) | One transform at a time plus the file list |
| How do I separate features and delayed outcomes? | [Quote example](examples/research/quote_parts.py) | One daily input and its smaller output |

Install [the core environment](README.md#run-a-real-experiment) and run from the checkout. These helpers are optional. A database with a well-tested point-in-time join can supply the same inputs.

## Inspect availability

```bash
python -m examples.research.arrival_scan ./events ./cache/arrival > arrival.jsonl
```

Use a dedicated input directory of Parquet files. Give each partition a distinct basename. The scanner compares bytes with SHA256 for repeated names and stops on conflicting copies. Repeated events across different names require a separate identity check. The scan reads UTC millisecond timestamps `timestamp` and `timestamp_received` and a string `event_type`. It counts missing clocks, negative differences and delay ranges for all rows with both clocks, with a second breakdown for `book` events. Rerunning writes the complete list again. Check the command's exit status and expected coverage before aggregating.

Check clock definitions and synchronization before interpreting differences. A vendor timestamp might describe delayed publication or a historical replay. Flag negative delays. Model the time your application could first use a record. Stress that time against slower arrival on matched examples.

## Align an unordered stream

```python
from ml_system.auto.asof import latest

known = latest(
    ["day-1.parquet", "day-2.parquet"],
    [10_000, 20_000, 25_000],
    clock="received_ms",
    values=["temperature", "pressure"],
    ties="reject",
)
age = known.index.to_numpy() - known.received_ms
fresh = known.loc[age.le(500).fillna(False)]
```

Supply one entity and a single observation type per call. Times are nonnegative signed integers in the same unit. Values must be finite numeric measurements. Output has one row per distinct requested time in ascending order, with the original receipt time retained. Join back by time if several decisions share a cutoff. Use `ties="mean"` only when concurrent measurements can reasonably be averaged. For ordered state updates, preserve their sequence upstream or reject ties. A rejected observation remains unknown until a later receipt. Include preceding history when splitting the query grid. Keep separate sessions independent.

The reducer assigns each record to its first eligible cutoff, retains the latest time in each bucket and fills gaps from preceding buckets. It does not sort the event history. With a very large grid, partition decisions as well. Check a pilot against a dense reference before scaling.

## Resume on a server

```python
from ml_system.auto.seal import sha
from ml_system.auto.shards import map_files

# In a trusted project script defining reduce_day(input_path, output_path)
recipe = {"script": sha(__file__), "settings": sha("settings.json"), "env": sha("requirements.lock")}
for part in map_files(inputs, "cache/features", reduce_day, recipe=recipe,
                      reserve_bytes=20 * 2**30):
    print(part.key, part.reused, part.receipt["stats"])
```

`inputs` maps stable partition IDs to distinct files. Emit one regular output file and return a dictionary of JSON statistics. Use one writer per trusted cache. Hash every dependency that can change the output, including helper modules, split, random seed and upstream fit state. The cache key combines partition ID, recipe and source content. A completed directory appears by atomic rename. Restart with the same arguments to validate outputs and reuse completed work. Concurrent editing of source files is unsupported. Incomplete temporary directories left by a hard shutdown are ignored. The disk reserve is checked before and after each transform. Limit peak temporary storage separately. Reading files to verify hashes costs I/O even on a cache hit.

Keep a manifest and independently pin final outputs for delivery. Receipts in a writable cache support recovery. They cannot authenticate the writer. Compare input coverage, duplicates, dropped rows, memory, wall time and the task metric against a smaller reference run. Learn preprocessing within the fit split. Combine validation predictions or sufficient statistics according to the actual metric.

## Example with delayed quotes

```bash
python -m examples.research.quote_parts ./daily ./cache/quotes --reserve-bytes 21474836480 > panels.jsonl
python -m unittest benchmarks.system.tests.test_asof benchmarks.system.tests.test_shards
```

Use one `YYYYMMDD.parquet` per UTC day. The [example schema](examples/research/quote_parts.py) assumes one token per non-overlapping five-minute market, receipt clocks and complete book snapshots. Adapt it for your venue. Duplicate observations with matching fields collapse. Conflicting snapshots at one millisecond invalidate that observation. Missing, stale, empty or crossed books remain missing. Report coverage against the expected calendar independently.

Only `obs_*` and `lag_*` are feature columns in the output panel. Reserve `in_*`, `out_*` and `slow_*` for scoring. Keep the forecast and action comparison separate. Include a no-action control, fees, spread, quantity limits, adverse delay and missing exits. A displayed quote is insufficient evidence of a fill.

## Which part of the delay costs accuracy?

Use [the latency study](examples/research/latency.py) when one frozen model predicts the change in midpoint from +500 to +5,500 ms. A later decision can change the entry price, the exit price and the set of rows you can evaluate. Measure each effect separately.

1. Save predictions **before** filtering on outcomes. The Parquet file needs integer `start` and `offset` keys from the example above and a numeric `forecast` for every row with an observation and a lag. Keep one row per key. Write row groups by UTC date for efficient filtering.
2. Record the SHA256 of the file before evaluation. Keep the manifest and its partition paths together. Use trusted local files. Choose observed date boundaries, disclose gaps and exclude any dates used for training.
3. Optionally add `--calibrate-from YYYYMMDD` to estimate one multiplier on earlier dates. The example uses all available later-clock outcomes from that date up to, but excluding, `--first`. Reserve separate dates for model selection if needed.

```bash
python -m examples.research.latency panels.jsonl forecasts.parquet \
  --digest "$FORECAST_SHA256" --first 20250115 --last 20250131 \
  --calibrate-from 20250101 --size 5 > delay.json
```

Read `fast_gain`, `fixed_exit_gain` and `slow_gain` on the same decisions. Each is the reduction in mean squared error against a zero forecast. First move only entry to +1,000 ms, then exit to +6,000 ms. Positive `entry_loss` or `exit_loss` means less predictive value. Their sum equals `total_loss`. The difference between the result on independently available rows and this matched comparison is `coverage_difference`. The optional calibration reports both samples separately. Inspect `daily_sums` for missing dates and uneven coverage. Intervals resample whole UTC dates in pairs and can be optimistic with correlated days.

`visible` requires displayed size on all four relevant sides and a nonzero forecast. Compare the direction-adjusted midpoint movement with `quoted_move` after crossing the spread on that subset. Negative forecasts use a hypothetical sale and repurchase. Inventory, fees, queue position and actual fills are outside this calculation. Future quote availability must never determine a live action.


## Do two feeds add information?

For complementary tokens on the same contract, first verify token identities,
payout conventions, data rights and clock semantics. Use one directory per
side with the schema above. Keep other assets and overlapping markets separate.

```bash
python -m examples.research.quote_parts up cache/up > up.jsonl
python -m examples.research.quote_parts down cache/down > down.jsonl
python -m examples.research.paired_quotes up.jsonl down.jsonl --fee .05 > grid.json
python -m examples.research.quote_episodes up down --fee .05 > events.json
```

Keep these manifests beside the cache and run from the same directory.
Here .05 is an example rate applied to p × (1 − p) per share on each side.
Choose a rate from the applicable rules and repeat with stressed costs.

* The first comparison uses the fixed decision grid. Count missing pairs,
  synchronous updates and mirrored prices before doubling the feature set.
  Compare models on identical rows using a later time period.
* The event scan walks every distinct receipt millisecond in a UTC partition.
  A new episode begins when both asks plus fees fall below one unit with
  sufficient displayed size. A gap over 500 ms on either side, an invalid
  state, a market change or loss of the discount ends the episode.
* At each delay, `edge` allows repricing, `limits` requires both original
  price limits, and `one_side` flags leg risk. Unknown quotes equal
  `episodes - known`. A discount can disappear and return. Only
  `continuous` requires it throughout every observed update to the cutoff.
  `continuous_refreshed_limits` also requires new messages on both sides
  and prices within the initial limits at the cutoff.

The unit is an observation or episode. Neither audit models queue priority,
simultaneous execution, hidden cancellations, balance constraints or returns.

### Measure the effect of recording frequency

If your display or training table throttles updates, try adding
`--chart-ms 250` to the event scan. This simulates keeping the first
receipt per market and the next receipt at least 250 ms after each saved
one. It compares the last displayed state to the full feed at the same
cutoff, using the same displayed signal times as the starting cohort.
`chart_100_comparable` is the denominator at 100 ms. `chart_100_overcount`
counts displayed discounts missing from the full feed, and
`chart_100_missed` counts the reverse. `chart_100_updated_reported`
excludes displayed discounts carried forward from the original sample.
These are endpoint comparisons. For uninterrupted spells use the
event counts. Match the actual recorder logic before transferring results.
