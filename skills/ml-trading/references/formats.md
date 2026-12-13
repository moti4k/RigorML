# Offline replay inputs

From the checkout run `python -m superml trading --help`. Python 3.12 and the standard library suffice. Each local file command reports the SHA256 of the entire input. Use JSON numbers, UTF-8, unique keys, ISO 8601 timestamps with explicit timezone and a single quote currency. Rates and returns are fractions. Charges are one-way basis points of notional. Keep the data and the original experiment specification with the results.

## Resting daily limits

```bash
python -m superml trading barriers skills/ml-trading/references/limits.json
```

The [fixture](limits.json) has a high above both targets. One buy never fills. The other could have filled before or after the high. Read `target_bounds` as bounds on a binary outcome. Aggregate bounds reflect feasible paths per call and may not occur simultaneously.

- `through` is the last exclusive bar boundary, `cost_bp` the charge per side. `bars` maps each symbol to an ascending array of complete UTC-day `start, open, high, low, close` records. Omit partial bars. Missing required days raise errors.
- Each `calls` entry has a unique `id`, `symbol`, `side` (`long` or `short`), input `available` time, `decision` time strictly before midnight `start`, integer `days` horizon, `entry` limit, `stop`, `target` and `p_target`. This probability is unconditional on filling and refers to a target before stop by the fixed expiry. Do not mix it with conditional win rates.
- Every signal counts. Future expiries are right-censored as a cohort. Unfilled calls earn zero with outcome zero. The first active bar can fill at a better open, otherwise a touch fills at the limit. A stop gap exits at the opening price. A newly marketable entry beyond its stop is closed immediately at that open. Target gaps get the limit. The final close liquidates an open position.
- Multiple paths can differ only in time. `ambiguous_outcomes` counts binary disagreements. The Brier interval is bounded per call. `mean_return_per_call` is a simple average per unit entry notional, with fees on entry and exit. It omits queueing, partial size, funding, borrow, impact and capital overlap. Do not compound it.

## Forecast rounds

Use `python -m superml trading panel my-panel.json`. Generate a complete example locally from the archived C91 forecasts.

```bash
python -c 'from benchmarks.system.trading_panel import RECEIPT, as_panel; import json; print(json.dumps(as_panel(json.loads(RECEIPT.read_bytes()))))' > my-panel.json
python -m superml trading panel my-panel.json
```

Top-level fields are `universe` (unique symbol strings), `control` and `candidate` (distinct method IDs), `threshold` (inclusive probability), `cost_bp` (list of integer charges) and `rounds` (at least six). Each round contains these fields.

| Field | Meaning |
| --- | --- |
| `available`, `decision` | Last input receipt and decision timestamp |
| `entry`, `exit` | Modeled fills after decision |
| `late_entry`, `late_exit` | Same positive delay on both legs with late entry before ordinary exit |
| `return`, `late_return` | Complete symbol to simple gross return maps, including symbols the strategy would skip |
| `p` | Method to symbol to probability of strictly positive ordinary gross return |

Every decision must follow the prior delayed exit. Forecast Brier uses all slots. A selected slot gets 1/N of starting cash each round and the unused slots stay in cash. Net slot factor is `(1+r)(1−fee)/(1+fee)`. Matched exposure distributes the same number of slots uniformly across the entire universe. Drawdown uses round ends and initial cash, so intraround losses may be larger. A three-round block interval is a diagnostic on equally spaced rounds. Use a longer series and dependence-aware design for inference. Input validation cannot prove an outside model was blinded.

## Daily spot rules

Supply `date,BTC,ETH,SOL` or another unique set of at least three symbols followed by one complete positive close per day and asset. Dates are UTC in `YYYY-MM-DD`. Use an investable 24/7 universe, at least 52 preceding days, 90 evaluation days and variation in every trailing 30-return window. Never forward fill weekends to use this adapter on session-based assets.

```bash
python -m superml trading rules my-prices.csv --start 2022-01-01
```

The start is the first **return end** day. With lag one the return ending on day i uses weights decided at close i−2 and traded at close i−1. The six locked rules are a 50-close gate, a 40% annualized volatility cap per sleeve, their product, two best 21-day assets, two worst seven-day assets and normalized inverse volatility. Ties use symbol order. Use the same specification for every period. A 365-day year is assumed.

Results include initial and final charges, drift before rebalancing, gross versus cost stress, total one-way turnover in units of pre-trade equity, calendar excess and an exposure-matched control. The family check requires at least three positive full calendar years. A short sample can only diagnose. The blocked upper quantile of centered maximum mean differences is subtracted from each arm's mean. This joint lower bound is descriptive under regime change or adaptive model search.
