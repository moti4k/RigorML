# Does the signal survive the spread?

[Research map](../campaign/STUDY.md) · [Quote diagnostics](../../ml_system/microstudy.py) · [Per-symbol results](quotes-c111.json) · [Reproduction](quote_study.py) · [Action matching](../../ml_system/behavior.py)

## C111 · A short-horizon counterexample

A predictive signal can fail a trade comparison. We used the five level-one [LOBSTER public samples](https://php.lobsterdata.com/info/DataSamples.php) for 21 June 2012, covering AAPL, AMZN, GOOG, INTC and MSFT. The 1,041,889 post-event updates are from one historical NASDAQ session. No private order history or capital was involved.

| Signal | 100 ms midpoint | 100 ms crossing | 500 ms midpoint | 500 ms crossing |
| --- | ---: | ---: | ---: | ---: |
| Queue size imbalance | +0.06590 | −3.50883 | +0.05961 | −3.50168 |
| Past second of order flow | +0.04388 | −2.95414 | +0.04016 | −2.92692 |
| Queue sign five seconds ago | +0.00795 | −3.55153 | +0.00955 | −3.54398 |

Entries are basis points per measured opportunity, including neutral decisions as zero. Each row uses the same clocks within a delay. There are 23,400 grid points across instruments, 14,341 with eligible history and 12,876 with observations at both ends at 100 ms. At 500 ms there are 12,389 measured intervals. Missing or invalid intervals remain unknown. Different coverage prevents interpreting the two columns as an isolated effect of delay. Every symbol had negative crossing results for each of the two proposed signals at both delays.

### Mechanics

1. Choose one decision every five seconds. At each requested time use the last visible snapshot, including the last update on an exact tie. Reject invalid or stale quotes. The historical source has venue timestamps. Real local receipt times were unavailable.
2. Take the sign of displayed bid size minus ask size. For an alternative, accumulate signed changes in best-level supply and demand over the previous second. A bid improvement adds new size and a bid deterioration removes old size. At unchanged bid, add the difference. Reverse signs for the ask. See [Gould and Bonart](https://arxiv.org/abs/1512.03492) and [Cont, Kukanov and Stoikov](https://arxiv.org/abs/1011.6402). Their targets and clocks differ from this diagnostic.
3. Delay the observation of entry by 100 or 500 ms. Measure one second afterwards. Use a maximum quote age of two seconds. A positive sign buys one displayed unit at ask and exits at bid. The reverse crosses bid then ask. Normalize by entry midpoint. Deduct each side's explicit fees separately. The study assumes zero explicit fees.
4. Keep signed midpoint movement, quoted crossing and after-fee values separate. A quote only represents visible supply. The diagnostic omits impact, fill probability, queue position, inventory, financing, borrow and simultaneous exposure. It cannot measure tradable returns. For a passive order, examine [queue assumptions](https://github.com/nkaz001/hftbacktest) and validate predictions against independent order events.

### Reproduce

Place the five unmodified level-one ZIPs from the [sample page](https://php.lobsterdata.com/info/DataSamples.php) in a private folder as `AMZN.zip`, `AAPL.zip`, `GOOG.zip`, `INTC.zip` and `MSFT.zip`. Run `python -m benchmarks.system.quote_study FOLDER new.json`. Compare the input hashes and outputs with the [receipt](quotes-c111.json). In the [LOBSTER format](https://php.lobsterdata.com/info/DataStructure.php), the study pairs the message and order book by row, scales integer prices by 10,000 and rejects halt sessions.

For a new instrument, supply one uninterrupted session in order. Columns are `seconds,bid,ask,bid_size,ask_size`. Use consistent price units, numeric seconds and a documented receive clock. The default horizon and step are one and five seconds.

```bash
python -m superml microstudy book.csv --delay .1 --horizon 1 --step 5 --max-age 2 --fee-bps 0
```

## Can we predict observable actions?

Use only authorized observations with a well-defined risk set, including inactive decisions. Avoid collecting identities. An exchange tape of completed trades leaves rejected orders, hidden inventory and missing opportunities unresolved. It cannot establish an operator's policy or net return. The [imitation study](https://arxiv.org/abs/2110.01325) motivates checking observables separately from underlying intent.

```bash
python -m superml behavior opportunities.csv --base spread --base volatility \
  --extra queue_imbalance --complete-opportunities
```

Supply numeric `decision`, `available` and `observed` in the same units. The first is a unique increasing decision clock. The second is the latest input release time and the third is when the action becomes known. Include contiguous `session` IDs, a prespecified observable `state` such as a liquidity bucket, and `action` equal to −1, 0 or 1. Include at least 32 sessions with sell, inactive and buy present on both sides. Numeric predictor names are explicit. Do not pass an outcome proxy or future state. The flag is the operator's attestation. The program cannot verify missing opportunities from a CSV.

The last quarter of sessions is reserved. Purge earlier rows with actions learned at or after the boundary. Compare a fold-local standardized logistic predictor with three controls on the same opportunities. Use training action frequencies, a state-only model and one joint rotation of the extra columns within each held session and state. Each held stratum needs at least two rows. The rotation is a diagnostic placebo that can use later values, never a deployed feature. Examine log loss, activity rates and paired session bootstrap intervals. The intervals condition on this fit and rotation. They do not correct for multiple strategy searches, correlated days or survivor selection. Record matched exposures, later sessions and separate net cash before drawing economic conclusions.

The included tests use synthetic panels with known actions. No real trader was identified or replicated.

## Different clocks, different questions

- **On chain** compare the first locally observable pool state to the state at inclusion. Distinguish RPC delivery, block commitment, expiry, failed routes and realized proceeds. Keep delisted tokens and aborted sales. Check [Solana commitment and expiration](https://solana.com/developers/docs/core/transactions/confirmation) and [Jito auction documentation](https://docs.jito.wtf/lowlatencytxnsend/). A public [operator notice](https://t.me/s/raydium/282) suggests testing endpoint degradation separately from a [documented chain outage](https://solana.com/news/02-06-24-solana-mainnet-beta-outage-report). Those are different events. A social claim by itself supplies no trading evidence.
- **Prediction markets** match actual [resolution rules](https://docs.polymarket.com/concepts/resolution), settlement sources and related events. Rebuild the [book](https://docs.polymarket.com/market-data/realtime-data), account for [fees](https://docs.polymarket.com/trading/fees) and check [Kalshi complementary bid conventions](https://docs.kalshi.com/getting_started/orderbook_responses) before comparing venues. Verify current and historical rules separately. Test calibration over all eligible questions and cash flows on the actual actions.
