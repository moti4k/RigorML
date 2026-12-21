# From forecasts to cash

A forecast can improve the average Brier score and lose on the contracts that actually fill. A hedge can earn on every completed pair and lose overall. These two offline checks expose the denominators behind both claims.

From the repository root, try the [fictional ledger](example.json) and [paired block example](blocks.json).

```sh
python -m rigorml auto execution-audit benchmarks/system/auto/execution/example.json
python -m rigorml auto block-search benchmarks/system/auto/execution/blocks.json
```

The ledger contains four requests. Two complementary buys in market A lock in 0.16. An unpaired buy in B loses 0.93. A fourth request moves outside the cap. The three fills together lose **0.77**. The report flags `profitable_pairs_hide_total_loss`. Neither command makes network requests or sends orders.

## Prepare a ledger

Use one currency, a fixed horizon, buy-only positions held through resolution and two complementary outcomes paying one unit in total. Use a separate input for every execution scenario. Exclude instruments with a different payoff, sales, transfers, early closes, funding or rebates unless the accounting is extended first.

| JSON field | Meaning |
| --- | --- |
| `mode` | `ledger` for recorded fills or `replay` for an explicit simulation. Preserve the source and simulator version with the input. |
| `scope` | `all_intents` includes blocked and failed attempts. Use `fills_only` when that denominator is missing. |
| `expected_count` | Independently counted rows for this scope. Check identifiers against the source before export. A count alone cannot detect a substituted attempt. |
| `reference_kind` | `ask` for the offer at decision, `mid` for a midpoint or `print` for a trade reference. |
| `rows` | One row per unique request. Consolidate partial executions by summing quantity, principal and fees. Keep retries distinct. |

Each row requires `id`, `market` and `block` strings. Group a whole market into one time block even when it receives multiple orders. Use `side` 0 or 1 and `winner` 0, 1 or `null` for pending. Enter `forecast` and `reference` in the purchased side's coordinates, between zero and one. Convert the probability to the chosen side before export.

| State | Evidence |
| --- | --- |
| `filled` | Positive `shares`, positive `principal` excluding fees, and explicit nonnegative `fee`. For a settled ledger, optional `ledger_net` must reconcile within 0.000001. |
| `local_block` | Request stopped before submission. |
| `no_fill` | Known unfilled request under this mode. |
| `missing_depth` | Insufficient market data to simulate the attempt. |
| `unknown` | Request outcome unresolved. An error alone cannot establish no fill. |

Omit cash fields on unfilled rows. Include `available_ms` for the last required input, `decision_ms` and, for settled rows, `resolved_ms` together. These check ordering only. An archived forecast without receipt timestamps stays usable with a limitation flag. To diagnose first-unit affordability, supply `cap`, `decision_unit_cost` and `arrival_unit_cost` in identical fee-inclusive units. Use null for missing prices. A displayed first unit says nothing conclusive about queue priority or available size.

Use `--expect SHA256` to bind a run to previously frozen input bytes. Keep the file private. The report omits request, market and block identifiers. Check the original execution trail and resolution source separately. For example, Polymarket documents [order types](https://docs.polymarket.com/trading/place-orders) and [published payouts](https://docs.polymarket.com/market-data/public-analytics). Never apply current venue rules to an old capture without checking the version.

## Interpret discrepancies

1. Compare Brier loss across supplied requests, individual execution states, filled rows and filled shares. Negative `brier_delta` favors the forecast. Share weighting describes realized exposure and depends on fills. It is unsuitable as an unbiased forecast objective. Look for changes in sign across whole-block exclusions.
2. On settled fills, let `p` be the side forecast, `r` the reference price, `q` quantity, `y` payout per unit, `c` principal and `f` fees. Sum `q(p−r) + (qr−c) − f + q(y−p)`. The terms isolate gross forecast edge, price difference, fees and outcome residual. A price difference against a midpoint includes spread. A large residual alone cannot distinguish selection, sample variation and model error.
3. Pair equal quantities on opposite sides using proportional cost per side. Compare paired and residual results within the same settled subset. Pending positions contribute the smaller and larger possible payouts to the bounds for recorded fills. Unknown requests are outside these bounds. `supplied_complete_net` stays null for a selected ledger, missing execution evidence or pending fills.
4. Remove the best one and three **profitable markets**, including every leg. Also inspect the worst result after removing one entire observed block. This is a concentration diagnostic. A tiny sample can lose all its wins by construction.

## How much did searching help?

Use `block-search` with an ordered list of unique block IDs, a baseline vector and one equal-length vector per candidate. Input values are **additive** gains in a common unit, higher is better. For a loss use negative summed loss at equal exposure. Never sum ratios such as Sharpe. Omit a block from every comparison if any entry is null. Keep confirmed zero activity as zero. Include failed alternatives.

The command subtracts the baseline, then applies the same sign to every candidate within a block. It counts how often (a) the observed winner alone and (b) the best arm after repeating selection equal or exceed the original gain. The example has two common blocks. The two fractions are 1/4 and 2/4. The latter preserves the actual choice among alternatives. Exact enumeration runs for up to 16 blocks within a work limit. Larger comparisons use seeded draws. Set `--draws` and `--seed` for that case.

These fractions are descriptive stress tests. An inferential interpretation would require independent blocks with jointly sign-symmetric contrasts under the null. Overlapping positions, serial dependence, missing periods and unlogged tuning can violate the assumptions. Freeze the next experiment before collecting a new window. See [Winkler et al. on exchangeability and symmetry](https://doi.org/10.1016/j.neuroimage.2014.01.060) and [White on strategy selection](https://doi.org/10.1111/1468-0262.00152). This implementation uses synchronized sign changes and does not implement White’s bootstrap.

For the next test, distinguish the [visibility of the inputs](../receipt/README.md) from [execution after the decision](../../CROSSING.md). [Lehalle and Mounjid](https://arxiv.org/abs/1610.00261) motivate checking how latency and fill selection interact for passive limit orders. Crossing a displayed ask needs its own execution assumptions.
