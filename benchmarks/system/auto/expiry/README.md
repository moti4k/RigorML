# A price can outlive a contract

The [M6 study](../m6/README.md) suggested testing independent volatility after subtracting the market move. Would it also work near a scheduled closure? We registered a comparison on four new contract groups and periods. **The challenger beat both controls twice. Three wins were required.** Keep it optional.

[Design](PROTOCOL.md) · [Tape follow-up](TAPE.md) · [Every window and stress](results.json) · [Mark and funding hashes](marks.sha256) · [Trade hashes](tape.sha256)

## Forecasts

Each row averages two non-overlapping 24-hour windows ending two hours before the scheduled cutoff. Both the nine peers and the departing leg stay in the ranking. A filter requiring continued activity after the exit would drop one of ten names per event. Funding changes the measured long outcome by up to 9.17 basis points here. It changed no quintile membership, so gross and funded RPS agree. Lower is better.

| Contract and original notice | Uniform | Independent | Relative independent | Joint |
|---|---:|---:|---:|---:|
| [WAVES](https://www.binance.com/en/support/announcement/detail/f65faeeefe07417a8b6dd2900ba8da7e) | 0.160000 | 0.153862 | 0.155097 | 0.155236 |
| [RNDR](https://www.binance.com/en/support/announcement/detail/d1f2ae8d99b24439a7a900caa9bb6b3b) | 0.160000 | 0.155751 | 0.154676 | 0.154881 |
| [FTM](https://www.binance.com/en/support/announcement/detail/aec6fcbc84b749eeab6690e6bcac2f3d) | 0.160000 | 0.162723 | 0.161911 | 0.162744 |
| [EOS](https://www.binance.com/en/support/announcement/detail/1e89a9ca957c4b0ca7502e60b993e201) | 0.160000 | 0.160551 | 0.157794 | 0.157359 |
| **Mean** | 0.160000 | 0.158222 | 0.157370 | 0.157555 |

The relative baseline led on average. In the three cases without a post-cutoff candle count the ordering reversed by 0.000030 versus joint. Four event-selected groups cannot estimate performance over a full point-in-time universe. Three involved migrations. These are contract exits, not evidence that the underlying asset went to zero.

## Which records could have been traded?

All four had positive candle counts the preceding hour. [Exchange archives](https://github.com/binance/binance-public-data) kept publishing mark and funding observations after each scheduled cutoff. Neither proves executable volume. Verify the raw IDs, quantities and prices behind aggregate records before treating them as matched activity.

| At or after cutoff | Mark rows | Funding rows | Raw records on exit date | IDs matched to aggregate records |
|---|---:|---:|---:|---:|
| WAVES | 471 | 58 | 6,349 | 0 |
| RNDR | 375 | 46 | 7,256 | 0 |
| FTM | 615 | 76 | 9,633 | 6 |
| EOS | 255 | 31 | 8,106 | 0 |

For FTM four [aggregate records](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Compressed-Aggregate-Trades-List) at +4.023 seconds covered the same six IDs counted in the hourly bar. The last raw record was at +31.507 seconds. The 9,627 unmatched FTM rows all had one price. The other three contracts each also had a single unmatched price. We cannot infer the exact transaction type from these files. Do not model those rows as fills. The initial raw-count check stopped on this conflict. After adding the ID check all frozen predictions matched exactly.

[Funding](https://www.binance.com/en/support/faq/detail/360033525031) was a signed debit for a constant long quantity, computed using the nearest hour's opening mark divided by the initial mark. Across primary and overlapping stress windows there were 356 payment applications, no ambiguous boundaries within five minutes and at most 10 ms timestamp offset. In the stress only, exit the departing contract two hours early, hold cash and test additional haircuts of 1% and 5%. The assumed marks omit fees, impact, margin, liquidation and fill uncertainty. No live trades, forced settlement estimates or claims of realizable returns.

## Reproduce locally

Check archive terms for your use. Retrieve the selected files only, compare exchange checksums and require the pinned file digests during evaluation. No account or network is needed after fetching. Use Python with NumPy, pandas and threadpoolctl, then replace SHA256 with the printed receipt.

```bash
python -m benchmarks.system.auto.expiry.fetch contracts
python -c 'from pathlib import Path; from benchmarks.system.auto.expiry.fetch import tape; print(*tape(Path("contracts/tape")))'
python -m benchmarks.system.auto.expiry.study contracts exit-lock.json
python -m benchmarks.system.auto.expiry.study contracts exit-lock.json --audit SHA256
python -m benchmarks.system.auto.check_finance
```
