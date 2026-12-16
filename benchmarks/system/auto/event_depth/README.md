# How much execution can a public tape establish?

[Marketlens, CC BY 4.0](https://doi.org/10.5281/zenodo.21933084) covers 288 consecutive five-minute BTC contracts on June 15. We selected one observation 90–150 seconds into each market, missing 18. Each of the remaining 270 markets contributes two passive scenarios for five units. The [frozen study](PROTOCOL.md) specifies arrival, expiry and joins.

| Diagnostic | Count out of 540 |
| --- | ---: |
| Touch or trade through | 442 |
| Exact quote traded | 427 |
| Enough exact volume under aggressor-side interpretation | 399 |
| Also clear the displayed queue | 96 |
| Also received by the cutoff | 95 |
| Clear the displayed queue under resting-side interpretation instead | 66 |

These are alternative scenarios. Cancellations, new arrivals, hidden priority, fees and our order's effect are unknown. Neither scenario identifies fills. For an immediate cross of 100 units the last price and VWAP differed on 112 sides, versus two sides at size five. The midpoint Brier scores were 0.185535 and 0.191648. Tilting toward the previous resolved event gave 0.183662 and 0.195206. The change failed to improve both halves. Recorded resolution also lagged close. Settlement and actual redemption are distinct.

## Why keep both interpretations?

The [dictionary](https://huggingface.co/datasets/marketlens/polymarket-btc-5m-l2-depth/blob/edbe1c79a0c4abd6cb7985b3b05be6db4ffc633d/README.md) suggests a resting side. Of 169 first exact-quote matches within 250 ms, 166 look consistent with aggressor convention. The [exploratory check](SIGN.md) used 858 other snapshots from the same day. Equal-market agreement was 97.55% and 98.01% by event time. The shifted control gave 57.35% and 50.38%. With receipt ordering, 117/226 and 137/224 matched events already had platform times at or before the snapshot. Check each feed against known trades before signing flow. See [market and user streams](https://docs.polymarket.com/market-data/realtime-data) and [trade identification](https://arxiv.org/abs/2604.24366).

## Try a book or reproduce the study

Use [example.json](example.json). Prices are integer ticks with an explicit scale. Each print carries instrument, id, event and receipt milliseconds, price, quantity and reported side in order. Supply synchronized timestamps and a single outcome. A print at arrival cannot fill the hypothetical order. The market close is exclusive.

Run the archive checks with the three Parquet files in [the pinned study](../acquisition/TAPE.md), using NumPy and PyArrow. Compare with [results](results.json) and [independent reconstruction](sign.json).

```bash
python -m rigorml trading tape-audit benchmarks/system/auto/event_depth/example.json
python -m benchmarks.system.auto.event_depth.study DATA_DIR
python -m benchmarks.system.auto.event_depth.recheck DATA_DIR
```
