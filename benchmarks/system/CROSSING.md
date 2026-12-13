# A positive price signal can lose money

[Home](../../README.md) · [Quote diagnostics](MICROSTUDY.md) · [Early results](crossing/early.json) · [Later results](crossing/later.json)

**The simulated decision was to stay flat.** The most favorable active rule in the early period required agreement among best-level imbalance, five-level imbalance and one second of signed quote flow. It remained positive before fees in all six later files. At a hypothetical 0.5 basis points per side the later average fell to **−0.808 bp** per measurable round trip. There were no orders or actual fills.

## What survives a delay?

BTCUSDT perpetual futures, later six files, one-second holding interval. These are averages over the measurable decisions of each rule. The rules choose different times. Higher conditional averages need not give a greater total or a better risk profile.

| Rule | Measured trips at 250 ms | Midpoint at 250 ms | Cross at 0 ms | Cross at 250 ms | Cross at 750 ms | 250 ms with 0.5 bp per side |
|---|---:|---:|---:|---:|---:|---:|
| Agreement | 23,818 | +0.207 | +0.278 | +0.192 | +0.104 | −0.808 |
| Best queue | 32,164 | +0.187 | +0.246 | +0.173 | +0.099 | −0.827 |
| Five levels | 45,338 | +0.156 | +0.202 | +0.142 | +0.081 | −0.858 |
| Signed flow | 69,922 | +0.073 | +0.086 | +0.059 | +0.027 | −0.941 |
| Momentum | 24,707 | +0.098 | +0.122 | +0.083 | +0.048 | −0.917 |
| Reversal | 24,707 | −0.098 | −0.152 | −0.112 | −0.077 | −1.112 |

One basis point is 0.01%. Agreement generated 23,942 later decisions at 250 ms. **124 could not be measured** because one side was unavailable, too small or across a broken segment. Counting those outcomes as flat would hide execution risk. The implied break-even fee was only about 0.096 bp per side before additional costs. The 0, 0.5 and 2 bp assumptions are sensitivities. Check the actual contract, fee tier and market impact separately.

### Scope and provenance

The [public depth files](https://huggingface.co/datasets/predict-quant/binance-future-orderbook/tree/b8590b83452d7a32fbb274ff7741b6db000b3984/BTCUSDT) contain 7,236,593 rows across twelve partial files in March 2026. We checked 20 price levels per side for order, positive size and prices, and used the arrays as full depth snapshots. Files are named 05, 06, 07, 09, 10, 11 for exploration and 12 through 17 for the later check. File boundaries are not always UTC days. We retained the original file order and used 480 segments, with interruptions, repeated clocks, reset events and mismatched sequence links breaking histories.

We use the recorded event clock `E`. Network receipt and order arrival are unknown. All rules decide every five seconds using quotes at or before that clock. Imbalance is the signed size difference divided by the sum. Thresholds are 0.6 at level one and 0.4 across five levels. The signed-flow rule uses best-quote price and size changes over the prior second. The other pair follows or reverses the prior one-second midpoint move. A zero direction means no action.

The selection statistic is mean after-cost value per measurable trade on the first six files at 250 ms with at least 1,000 observations. The active winner also needs to beat abstention. Early and later measurements run sequentially in one script. The other latency columns are sensitivity tests. These observations share market regimes and should not be treated as independent rolls of a die.

For 0.001 BTC the simulation buys at the ask and sells at the bid, reversing their temporal order for shorts. Both relevant displayed sizes must suffice. We reject measurements across bad clocks, stale states, invalid quotes and resets. We normalize by the original decision midpoint. The study omits queue competition, slippage beyond the visible quote, missing fills, liquidation, funding, contract restrictions and portfolio exposure. It cannot establish profitability.

[Gould and Bonart](https://arxiv.org/abs/1512.03492) study next-tick direction in equities. [Cont, Kukanov and Stoikov](https://arxiv.org/abs/1011.6402) study contemporary price changes and order flow. Moving the flow window entirely before the trade and checking executable sides are separate transfer tests.

## A second attempt on later files

The initial trade did not cover the modeled fee. We [registered a follow-up](https://github.com/moti4k/superml/commit/6660104) on the 14 following partitions, March 18–31. Could a longer hold amortize the same cost? Both versions use the agreement rule, identical entries on a new **15-second grid**, a 250 ms delay and a 0.5 bp fee per side. We score an entry only if both exits can be measured. That filter applies during evaluation, never to the entry signal.

The [paired results](crossing/horizon.json) include 9,682,626 additional depth rows. There were 21,853 matched trips and 147 unresolved decisions. Mean modeled net moved from **−0.801 bp** at one second to **−0.539 bp** at ten. The longer hold improved the result on all 14 files and cleared zero on none. The longer hold also takes more market risk. Repeating on one instrument over the same month leaves other regimes untested.

### Reproduce

```bash
python -m benchmarks.system.btc_data private-books --download --workers 2
python -m benchmarks.system.btc_replay private-books new-report
python -m benchmarks.system.btc_horizon later-books new-horizon.json --download --workers 2
python -m superml crossing my-quotes.csv --delay 250 --size 0.001 --fee 0 .5 2
```

The two download commands request only the pinned public parquet partitions. For your own CSV use `ms,bid,ask,bid_size,ask_size,bid_five,ask_five,segment`. Use one instrument, ordered numeric milliseconds, five-level cumulative quantities including level one and a nondecreasing segment number. Increment it whenever a snapshot resets or a predecessor is missing. Supply comparable positive price and size units. The local command does not download any data.
