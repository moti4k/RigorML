# How much volume actually traded at the quoted price?

[Protocol](PROTOCOL.md) · [Daily results and calibration counts](results.json) · [Trade hashes](prints.sha256) · [Quote hashes](../receipt/files.sha256) · [Previous quote study](../receipt/README.md)

A direction can look promising until we ask which passive orders could have traded. At a 250 ms assumed delay, 26,663 decisions had usable outcomes. On the signal side, 14,191 cleared a tiny order by itself. Only 63 cleared the displayed queue plus that order. On the 61 of those 63 with measurable five-second changes, the midpoint moved **−1.18 bp** on average in the order direction.

## Queue sensitivity

Each row starts with the same 26,961 decision times over BTCUSDT and ETHUSDT on 1 May, June, July and August 2026. A positive imbalance selects the bid, a negative imbalance the ask. Opposite orders reverse this rule. The price must remain at the same-side best at arrival. A changed best counts as a miss. Count opposite aggressors at that exact price only, after the first 100 ms through expiry at one second.

| Side and delay | Unresolved | Best changed | Order alone | Displayed quantity + order | Mid move on hits | Mid move on misses | Hit markout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Signal · 250 ms | 298 | 4,568 | 14,191 | 63 | −1.177 | +0.440 | −1.160 |
| Signal · 750 ms | 284 | 8,743 | 11,636 | 78 | −1.193 | +0.453 | −1.176 |
| Opposite · 250 ms | 298 | 4,567 | 16,928 | 1,721 | −0.874 | −0.406 | −0.857 |
| Opposite · 750 ms | 284 | 8,742 | 13,584 | 898 | −0.932 | −0.431 | −0.915 |

Moves start from the decision midpoint. Markouts start from the proposed order price. Both end five seconds after arrival and use the order direction in basis points. Averages weight each measurable observation equally. Unresolved five-second prices stay out of these averages, including two signal hits at 250 ms. Differences between hits and misses are conditional associations. The scenarios have different coverage and cannot identify the causal effect of latency.

## Can observed features predict the primary threshold?

Logistic regression used six features available on the receipt clock. Each asset has its own May and June training data and a constant baseline equal to training frequency. Lower Brier loss is better.

| Day | Asset | Hits / rows | Constant | Logistic | Mean logistic prediction |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 July | BTC | 15 / 3,471 | 0.0043063 | 0.0043038 | 0.266% |
| 1 July | ETH | 15 / 3,280 | 0.0045617 | 0.0045575 | 0.132% |
| 1 August · primary | BTC | 1 / 2,698 | 0.0003749 | 0.0003745 | 0.223% |
| 1 August · primary | ETH | 3 / 2,641 | 0.0011348 | 0.0011354 | 0.174% |

**Decision.** Leave the baseline in place. The primary check had only four hits, with different loss directions across assets. One day cannot establish stable calibration. The queue calculation ignores other prices, cancellations, hidden liquidity, lost priority, matching rules and impact. Top-of-book snapshots and aggregate trades cannot tell us the actual position of a hypothetical order. No fees, exit trades or profits are estimated.

The [trade-based queue modeling example](https://hftbacktest.readthedocs.io/en/latest/order_fill.html) motivates the sensitivity check. [Albers et al.](https://arxiv.org/abs/2502.18625) study fill selection with exchange orders. These historical proxies cannot reproduce their order-level evidence.

## Reproduce

From the checkout, `python -m benchmarks.system.auto.passive.replay` verifies counts, baseline loss, sources and the report without market data. For a full rerun, use the [receipt study](../receipt/README.md#replay) to obtain the eight top-five snapshot files under `books`. The following optional commands fetch the corresponding [Binance public aggregate trades](https://github.com/binance/binance-public-data) into a fresh directory. Check terms before downloading. Input files remain local.

```bash
mkdir prints
for symbol in BTCUSDT ETHUSDT; do
  for month in 05 06 07 08; do
    file="$symbol-aggTrades-2026-$month-01.zip"
    curl -fL "https://data.binance.vision/data/futures/um/daily/aggTrades/$symbol/$file" -o "prints/$file"
  done
done
python -m benchmarks.system.auto.passive.evaluate books prints volume.json
```

Pass `volume.json` and its printed SHA256 to `python -m benchmarks.system.auto.passive.replay` for an independent summary. The reader checks the archive list, file hashes, timestamps and contiguous trade IDs before calculating features. The eight sessions contained 9,049,703 aggregate trades and 13,521,634 snapshots.
