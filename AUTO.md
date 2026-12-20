# Run a local RigorML project

[Plan an advisory team](TEAM.md) locally. Explicit `auto team --execute` sends role packets to Codex.

[Compare boosting methods on a development CSV](benchmarks/system/auto/BOOST.md#run-on-your-data) and inspect how much each day or fold influences the decision.

[Go beyond the catalog](benchmarks/system/auto/frontier/README.md) · [Generate features from model errors](benchmarks/system/auto/directions/README.md)

[Quickstart](README.md) · [Studio](STUDIO.md) · [Verification runs](benchmarks/system/auto/README.md) · [На русском](README.ru.md#проект-одной-командой)

Start with the [core environment](README.md#run-a-real-experiment) in a trusted checkout. This workflow reads a task card and a local file, runs bounded CPU trials, freezes one choice and verifies it before scoring held-out rows. The runner works offline. It never submits a job to an external service.

Working outside the seven built-in routes? [Start from a free-form task](OPEN.md), submit an independently developed model, run a scientific ablation or use the progress ledger without changing the project's evaluator.

For a longer study, [plan a campaign](ALLOCATION.md) before choosing a single run. Supply a deadline with a time zone and cost the final verification separately.

**[Unattended run](UNATTENDED.md)** · Use one wall budget for training, optional public lookup, recovery and delivery on Linux or macOS.

## First project

```bash
python examples/research/digits.py .rigorml-runs/digits.csv
python -m rigorml auto run .rigorml-runs/first .rigorml-runs/digits.csv examples/research/digits.json
```

Read `.rigorml-runs/first/report.md`. It identifies the decision, forecast changes, alternative trials and follow-up checks. The first JSON line on stdout contains a receipt. Keep it outside the run directory if another process can write to the run. The second line contains the measured score.

To pause before scoring, use a **new directory** and append `--stop-after-freeze`. Supply the original files and the printed receipt to resume. The same command checks a completed run.

```bash
python -m rigorml auto run .rigorml-runs/second .rigorml-runs/digits.csv examples/research/digits.json --stop-after-freeze
python -m rigorml auto verify .rigorml-runs/second .rigorml-runs/digits.csv examples/research/digits.json --expect RECEIPT
```

Replace `RECEIPT` with the 64 hexadecimal characters. A changed input, card, prediction, relevant implementation or saved report fails verification. Keep the same checkout, library versions and numerical environment for a refit. Each run owns its directory. If a verification process dies, check that it has exited before removing its empty `.verifying` directory. The receipt protects reproducibility when stored independently. A user with full access to data and source code can still inspect labels. For a submission-grade evaluation use an independent evaluator.

## Choose the search depth

```bash
python -m rigorml auto plan examples/research/digits.json --effort quality --fit-workers 3
python -m rigorml auto run .rigorml-runs/deep .rigorml-runs/digits.csv examples/research/digits.json --effort quality --fit-workers 3
```

| `--effort` | What runs on a supervised card | When to try it |
| --- | --- | --- |
| `fast` | Starter portfolio and at most one ordinary proposal | Check the pipeline or get an early result |
| `card` (default) | Standard policy up to the card's cap | Keep the existing research design |
| `quality` | Reserve three proposal slots for two learners and a mixture. Remove the runtime penalty for repeated branches | Test whether additional fits justify their cost |

Keep the same split, purpose and evaluator. The time limit is checked between stages. A fit can run past it. Auto refuses to grade an overrun. A proposal can require multiple fits. For example, Quality with eight slots leaves five ordinary trials. **To fund three extra slots**, increase `trials` to 11 before starting and budget enough seconds. In Quality, each slot above 12 can fund a new inner-fold experiment. The [extended search](benchmarks/system/auto/long_search/README.md) screens similarity, interactions, tails and direction before the single ensemble comparison. The finite menu may run out early. Use [a reserved external batch](UNATTENDED.md#long-studies) when the task needs a different estimator. A requested specialist needs its own slot. Fixed starter and hosted policies use Card. Commands accept `--fit-workers 1` by default. Quality can use up to three independent fold processes, each with a single native thread.

Quality adds a 256-tree ExtraTrees model and a slower histogram booster on the inner folds. It combines them with starter predictions, merges duplicates and retains at most three components. Convex weights use log loss, Brier or squared error. Accuracy uses log loss to fit weights. MAE and ranking average the best three inner predictions measured by the target metric. Check labels decide promotion. Production requires a clear paired gain under the default guard. A competition may also promote if both check halves beat the margin. A time reserve can skip the extension. Read `decision.effort` in `arena/decision.json` for weights, costs, selection and fallback. [Results and failures](benchmarks/system/auto/effort/README.md).

Market cards retain their six contrasts. Quality averages the full history with up to two recent training suffixes, omitting short or constant suffixes. It requires two or more training sessions. Fast is unavailable here. The market evaluator retains its execution assumptions and no-action gate. Use one worker.

## Adapt the card

Copy the [classification card](examples/arena/card.json) or [depth card](examples/auto/market.json). Write the goal, unit of prediction, information known at decision time, data origin, cost of an error and a stable family name. Set `trials` and `seconds` for the search. The budget is checked between operations. Verification, source retrieval and reports take additional time. No trainer gets interrupted halfway through a fit.

| Domain | Input | Evaluation |
| --- | --- | --- |
| `table` | CSV with predictors, target and any group or time column | Classification or regression on unseen units |
| `forecast` | CSV in time order, causal covariates, period and optional series | Time split with an explicit gap where labels overlap |
| `text` | CSV with a document column | Keep related documents together |
| `waveform` | CSV with fixed-width numeric windows | Columns sorted lexically, windows available by the prediction time |
| `image` | CSV with a flattened square raster | Pad pixel indices with zeroes so sorting preserves order |
| `ranking` | CSV with nonnegative relevance and complete candidate groups | Group split, regression surrogate and `ndcg10` |
| `market` | Single-instrument CSV or Parquet | Matched opportunities in separate chronological sessions |

Use the [Arena contract](benchmarks/system/ARENA.md) for all domains except market. The local search compares starters and tests changes based on fit errors, existing study templates and feature transformations. The default policy is `adaptive`. `strong`, `uniform` and `random` provide controls. The optional card field `control` specifies a supported starter. CSV projects also produce `arena/report.html`, a recipe bundle, predictions and a separate Arena receipt. Use the nested receipt with Arena's `predict` command.

**If data is missing**, start with an acquisition plan. Check whether groups, rare outcomes, publication times, revisions and rights match the intended population. Use `--data thin` if only a small sample exists. No data will be purchased or shared.

```bash
python -m rigorml auto plan examples/arena/card.json --data missing
python -m rigorml auto coverage
```

The second command verifies the bundled notebook archive and counts each evidence type. It can take several seconds. [Read the census](benchmarks/system/auto/coverage.json).

**Forecasting.** A forecast plan includes a clock and history check. When one regularly observed pair fits the question, [freeze a short-context pilot](TIMECHECK.md) before the next periods arrive. Use a separate development file and keep the final audit untouched.

## Research boundaries

The plan lists questions to cover in a separate research pass. For the offline reading list the card's `family` and optional `exclude` list restrict retrieval. Supply source aliases, URLs and IDs as needed. Optional `available` and `unavailable` lists constrain the implementation and analogy search. Check unverified prerequisites before training. The list can contain two relevant method cards, a paper with page references and one analogy from a related task. Each comes with a scope or failure condition. A failed transfer can be informative. Relative to the task, some sources may still be poor fits.

Lookup happens after the decision. Its output can guide a new experiment on fresh data. `--skip-review` suppresses supplemental retrieval. The runner still includes prewritten algorithm templates. For a truly blind comparison, separate the people or processes who see historical solutions from the independent solver. To document a live literature search, use [fieldwork](ml_system/fieldwork.py) with a public description and log the sources actually read.

## Forecast a group of time series

For related, nonnegative series try [panel-forecast](benchmarks/system/auto/blind_series/README.md#use-on-another-panel). It holds back a training horizon to choose among individual methods and mixtures, supports a custom Python forecast and preserves each decision. Keep series with incompatible availability clocks separate. For a comparison with an optional fitted smoother use `panel-trial`. Check the result on a later period before switching.

## Five-second quote diagnostic

```bash
python -m rigorml auto run .rigorml-runs/depth quotes.parquet examples/auto/market.json
```

- Each row is an ordered, reconstructed snapshot. Supply `session`, `ms`, `segment`, `bid`, `ask`, `bid_size` and `ask_size`. One instrument and one unit system per file. Use unique, strictly increasing integer milliseconds, contiguous sessions and nondecreasing segment numbers within each session. Increment the segment on gaps, resets or out-of-sequence updates. Never mix raw deltas with snapshots.
- Optionally supply both `bid_five` and `ask_five` as cumulative sizes including the best level. For `signed_volume` use the incremental signed quantity since the previous row that had already become observable at this row. Do not join later trades. The included historical experiment used quotes only.
- Fit period and check period are specified in sessions. Reserve at least one later session for audit. The default recipe uses six contrasts plus abstention. It requires enough actions and positive check means in every check session for an active choice. An additional diagnostic reports the strongest rule meeting the action count alone. The receipt fixes all directions and clocks before audit.
- Midpoint movement, spread crossings and explicit per-leg fees use the same opportunities. A missing, stale or undersized quote removes the clock for all methods. Counts distinguish missing histories and unresolved actions. An inactive method has no observed trading edge. The simulator cannot determine actual fills, impact, borrow or funding.

Inspect `plan.json`, `choice.json` and `summary.json`. `complete.json` appears only after report creation. Do not treat an interrupted run as a completed result. [Read the four-instrument experiment](benchmarks/system/auto/README.md#five-second-order-book-check).

### Choose which hypotheses to run

Set the optional top-level `market_methods` list and match `trials` to its length. For example, `"market_methods": ["tree", "hurdle", "constant_gate", "tree128"], "trials": 4` isolates the chance of a nonzero move. The default list is `queue`, `opposite`, `linear`, `flow`, `tree`, `average`. Optional rules are `hurdle`, `constant_gate`, `split_sign` and `tree128`. Averages still fit their underlying estimators. Abstention is always included at no proposal cost. See [the ten-rule card](examples/auto/market-moves.json) or [a custom Python forecast](benchmarks/system/auto/move_gate/README.md#write-an-alternative-without-changing-the-engine).

In Studio open **Hypotheses** to inspect development eligibility. After verification, **Models** shows midpoint movement, spread costs, the net result and stress tests on the same decisions. **Data** separates missing history from missing outcomes. [Recorded example](benchmarks/system/auto/move_gate/README.md).

### Join your own trade tape

```bash
python -m rigorml auto join quotes.parquet trades.csv with-volume.parquet --lag-ms 250 --start-ms 1772668800000 --stop-ms 1772755200000
python -m rigorml auto run .rigorml-runs/with-volume with-volume.parquet examples/auto/market.json
```

Replace the example UTC millisecond boundaries with your verified tape coverage. The interval includes the start and excludes the stop. To run the market card, supply enough sessions for fit, selection and audit. Use the same instrument, time base and quantity units for both inputs. The join reads CSV, single-CSV ZIP and Parquet tapes in batches of 100,000 rows. Allow memory for the largest depth session, its input row groups and the trade batches, plus temporary disk space for two copies of the output.

Supply integer `transact_time`, positive `quantity` and boolean `is_buyer_maker`. When the buyer is the maker, the seller initiates and volume is negative. Include `agg_trade_id` for feeds with contiguous identifiers. Gaps, duplicates and clock reversals stop that join. A tape without IDs needs a separate coverage check. Missing observations cannot be distinguished from quiet time by timestamps alone.

At each quote, accumulate newly observable trades through the quote time minus the specified lag, including equality. Reset the increment at a session or segment change. The depth model subsequently takes a one-second difference of cumulative signed volume. The lag models information arrival. It is separate from the entry delay. Verify both before interpreting a change. Save the adjacent `.join.json` receipt with the input hashes, clock assumption, per-session row counts and output hash. [See the ETH comparison](benchmarks/system/auto/README.md#adding-trade-volume).

#### Separate trading sessions

If each session has its own file, use a local JSON list in book order. Each entry describes one independently verified interval. The session string must match the value in the book. Paths are relative to the list and must stay inside its directory. The two dates below are deliberately separated. Replace the sample digests with hashes of your verified files.

```json
[
  {"session":"0","file":"day1.csv.zip","sha256":"FIRST_SHA256","start_ms":1772668800000,"stop_ms":1772755200000},
  {"session":"1","file":"day3.parquet","sha256":"SECOND_SHA256","start_ms":1772841600000,"stop_ms":1772928000000}
]
```

Keep the list digest separately. Use it in place of the two command-line interval bounds.

```bash
python -m rigorml auto join quotes.parquet sessions.json with-volume.parquet \
  --lag-ms 250 --manifest-sha256 "$LIST_SHA256"
```

The join checks each file and its clocks through the last row, including trades after the final quote. ID continuity applies within each file. A gap between files carries no observations. The first signed increment resets at every session. For an uninterrupted tape spanning multiple sessions, use the single-file command instead. Neither mode can infer whether the collector dropped messages without observable gaps.


## Measure execution sensitivity

```bash
python -m rigorml auto friction .rigorml-runs/depth quotes.parquet examples/auto/market.json --expect RECEIPT
```

This replays a market project and measures a **fixed-action** break-even fee per leg. The slope comes from the two cost points applied to the same decisions with equal weight per session. A negative value means that the policy already loses after spread with zero fee. Inactive decisions have no threshold. Changing the decision policy when the fee changes requires a separate run. A missing or identical fee stress cannot identify a slope.

Use `--method queue` for an exploratory diagnostic. Evidence levels distinguish a claim (E0), code (E1), a repeatable simulation (E2), an untouched later evaluation with costs (E3), independently verified real fills (E4) and independently confirmed real performance history (E5). Only declare `--unseen` if the primary decision was committed before access to fresh periods. That statement is an operator assertion. A positive modeled delay and fee permit a conditional E3 ceiling on the primary decision. Post-hoc methods stay at E2. Contest rank does not upgrade evidence. Neither grade measures actual returns.

On the [historical depth panel](benchmarks/system/auto/README.md#five-second-order-book-check), the queue diagnostic broke even at approximately 0.125 bp per leg on BTC and 0.115 on ETH. The modeled base cost was 0.5. SOL and XRP were negative after spread alone. The fixed primary policy took no actions.

For a capacity-limited stream, [forecast window overflow](benchmarks/system/auto/launch_clock/README.md) and check changes in collection cadence before using missing outcomes as labels.
