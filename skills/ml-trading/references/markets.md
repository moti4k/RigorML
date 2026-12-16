# Market-specific evidence

## Daily prices and portfolios

Check instruments available on each historical date, delisting outcomes, quote currency, corporate actions, data revisions, session boundaries and applicable fees. Adjust a lookback only for information already known. Include dead listings. Disclose surviving baskets and stale prices. Separate selection within the basket from the timing of total exposure. Benchmark both against a static allocation chosen on development data. A static weight fitted to the entire evaluation period is a diagnostic only.

Roll holdings forward with realized price changes before computing target turnover. Charge initial entry, each rebalance, borrow and final liquidation. Include adverse gaps and fixed stop rules. A candle touching a target says nothing by itself about whether an earlier order filled. Bound outcomes under feasible intrabar orderings or obtain finer data.

## HFT and market making

Reconstruct the book in sequence, apply resets at gaps, and retain exchange and local receipt times. Sample information only at receipt. Estimate order arrival and cancellation times, including compute tails. Split by session and venue. Compare depth imbalance with signed flow and a spread-only baseline. Use markouts after arrival, matched across orders. Score adverse selection and inventory tails by time and regime.

Quotes alone cannot establish maker priority. Use trades, queue position or an explicitly conservative bound, observed cancellations, displayed size and partial fills. Reject reused liquidity, crossed books, stale prices and fills after acknowledgement of cancellation. Historical replay assumes negligible market impact. Run a capacity sweep and reconcile with observed fills before any execution claim. See [hftbacktest](https://hftbacktest.readthedocs.io/en/latest/order_fill.html) and [paper-trading limitations](https://docs.alpaca.markets/docs/paper-trading).

When two timestamped feeds are available, compare local and cross-venue activity in both directions. The optional [intensity replay](../../../benchmarks/system/auto/venues/README.md#try-your-own-feeds) checks the receipt clock, a common latency floor and event-time leakage. Separate total activity from its timing. Check clearance as a competing risk with touch loss and censoring. Neither event prediction nor aggregate opposing volume establishes execution.

## Crypto derivatives

Match contract multiplier, inverse or linear units, settlement asset, marks, collateral, maintenance brackets and funding schedule. Distinguish forecast, publication, eligibility and payment. Include borrow or recall of the hedge, partial fills on one leg, basis moves, liquidations within a bar, exchange outages and collateral concentration. Compare carry to the same hedge without a funding filter. A funding history lists cash events. It does not provide the prior forecast vintage. See [funding history](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History).

## Polymarket and Kalshi

Read resolution wording, official source, void states, trading cutoff, units and dispute rules. Build a payoff table including partial execution, opposite outcomes and disputed settlement before any cross-market comparison. Similar titles need not settle the same way. On [Kalshi](https://docs.kalshi.com/getting_started/orderbook_responses), derive complementary asks from the opposite bid at its own size. Check the historical fee schedule for the specific contract on [Polymarket](https://docs.polymarket.com/trading/fees) and model [resolution delay](https://docs.polymarket.com/concepts/resolution).

For [Polymarket v2 history](https://docs.polymarket.com/api-reference/markets/get-a-tokens-price-history), exclude every zero-resolution record before computing features, even if it falls inside the request window. Verify token identity and complete pagination. Use `python -m rigorml trading history PAGE.json --start START --cutoff DEADLINE --width BUCKET` with integer seconds in a checkout. Keep payouts separate. For paired markets, match event windows, keep distinct labels, align actual receipt times and deliberately change one feed's age as a control. If only archive stamps exist, describe the result as retrospective. Test that changing later observations and settlement markers leaves earlier predictions unchanged.

Compare model Brier against simultaneous midpoints before selection. Keep unfilled decisions. Cluster by underlying event and publication date. For a buy held through binary settlement decompose cash as expected edge at ask, execution versus ask, outcome surprise, then fees. Use `python -m ml_system.binary_ledger FILE.csv` in a full checkout for this narrow case. Escalate partial payouts, early exits and collateral flows to a contract-specific ledger.

## Memecoins and on-chain markets

Start with the launch universe, including abandoned tokens. Record slot, commitment, pool version, route, reserves, token restrictions and publication lag. Keep post-event fraud labels out of early detection features. Split by launch family and creator as well as time. Separate hazard detection, price forecasting and realizable net value. Measure false alarms per launch and usable lead time.

Test executable round trips for each size. Include price impact, token taxes, transaction and priority fees, failed inclusion, adverse ordering, removed liquidity and inability to sell. Stress unavailable exits explicitly. Use actual program semantics. A [constant-product example](https://docs.uniswap.org/contracts/v2/concepts/advanced-topics/pricing) cannot value every pool. A volume spike or backfilled quote is insufficient exit liquidity.

## Equities, futures, FX and options

Use as-released fundamentals, actual announcements and auction cutoffs. Verify tradability on holidays, suspensions, price limits and stock loan recalls. In futures and FX, use actual contracts, rolls, fix times, forward points and settlement calendars. In options, reproduce both sides of the surface at tradable expiries, contract adjustments, hedges, margin and exercise. Treat stale option marks and unquoted strikes as missing information.

## Observation checks

For integer-tick book snapshots and matched prints, use `python -m rigorml trading tape-audit example.json`. Check the side convention and compare event time with receipt time. For a finite rolling list, use `python -m rigorml auto overflow times.csv config.json choices.json` to test message pressure. Confirm coverage and isolate cadence shifts before interpreting missing labels. Around delistings, check absolute spot volume alongside its share and an earlier placebo window.
