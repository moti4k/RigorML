# Does a second market improve the forecast?

**Keep the single-venue control.** The equal blend failed the [prespecified test](PROTOCOL.md) on both venues. Giving one market five extra minutes produced an apparent improvement about 105 times larger on the other market. Align data availability before looking for a lead.

## Forecasts on eight dates

We scheduled 384 BTC windows lasting 15 minutes each, every half hour on eight dates from November 19 to December 11, 2026 UTC. Four Kalshi markets were missing from the November 19 response. All 380 remaining windows had usable forecasts. Three settled in opposite directions. Each venue kept its own label, including these disagreements.

Mean squared probability error (Brier score) is lower for better forecasts. The neutral forecast of 0.5 scored 0.25 on both venues. Shrinkage puts 10% on neutral. Gain is own loss minus equal-blend loss. Positive favors the blend.

| Outcome | Own | Other alone | Shrinkage | Equal blend | Gain | 95% day bootstrap |
|---|---:|---:|---:|---:|---:|---:|
| Kalshi Yes | .194163 | .195115 | .194512 | .194567 | −.000404 | [−.001080, +.000286] |
| Polymarket Up | .196141 | .195347 | .196220 | .195673 | +.000468 | [−.000155, +.001086] |

The blend won four days and lost four on each venue. In the first and second halves, gains were −.000288 and −.000518 on Kalshi, +.000411 and +.000525 on Polymarket. Neither lower bound cleared zero. The [full report](report.json) includes daily losses and 10,000 paired draws of whole dates with replacement. These intervals describe eight observed days. Shared asset shocks, API changes and selection of dates limit generalization.

## Where a false lead can come from

1. **Different reference prices.** Match exact event start and end, including timezone. The [Kalshi sample](https://external-api.kalshi.com/trade-api/v2/markets?series_ticker=KXBTC15M&min_close_ts=1796084099&max_close_ts=1796084101&limit=2) references BRTI. The [Polymarket sample](https://gamma-api.polymarket.com/markets/slug/btc-updown-15m-1796083200) references Chainlink. We recorded two versions of the latter's wording, with 236 and 144 matches. The later one explicitly describes 60-second averages at both ends. We required all populated resolution status fields to agree, including the change from `umaResolutionStatus` to `resolutionStatus`. In the three disagreements the blend hurt both forecasts. This partition uses final outcomes and cannot inform selection.
2. **Different clocks.** Compare the [Kalshi](https://docs.kalshi.com/api-reference/market/batch-get-market-candlesticks) one-minute closing Yes midpoint at +300 seconds with the [Polymarket](https://docs.polymarket.com/api-reference/markets/get-a-tokens-price-history) five-minute Up record stamped +300. Allow the full bucket and 30 seconds before a hypothetical decision at +630. The archive cannot establish receipt times or identical sampling conventions. With only Kalshi moved to +600 on the same 380 windows, the blend gain changes to −.014773 on Kalshi and +.049318 on Polymarket. This comparison confounds source with freshness.
3. **Outcome leakage.** Discard every zero-resolution record, even inside the forecast window. In the matched sample, 312 histories had at least one such binary value, 68 had only nonbinary ones and 28 had multiple zero-resolution records. We found 96 nonbinary records of this kind. Neither endpoint price nor timestamp alone identifies all anomalies. Obtain labels from separate settlement metadata. Replacing later observations and inserting a zero-resolution record at +300 left all 380 primary forecast pairs unchanged.

For a new study, capture local receipt times, exercise the same latency constraints on both feeds and evaluate fresh dates. Executable size, fees, fills and profit remain unmeasured.

## Reproduce the checks

Use a checkout with Python 3.11+ and NumPy. The first command works offline. It recomputes primary scores, intervals and decisions from the eight daily summaries. It cannot verify raw observations by itself.

```bash
python -m benchmarks.system.auto.binary.verify
```

For an optional live download, start in the checkout root. The following commands use public GET requests through curl and write into a fresh directory. The downloaded responses stay local. Keep each snapshot separate.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cd "$(mktemp -d)"
python -m benchmarks.system.auto.binary.fetch
python -m benchmarks.system.auto.binary.evaluate
python -m benchmarks.system.auto.binary.diagnose
python -m benchmarks.system.auto.binary.verify --raw
```

The last command requires the [exact 456 response hashes](raw-hashes.json) and checks the matched rows and all summary fields. A new download can differ as [Kalshi archives roll over](https://docs.kalshi.com/getting_started/historical_data), price resolution changes or metadata is revised. Record a new study separately. The repository contains aggregates and digests only.

To inspect a single complete Polymarket v2 token page with known epoch-second boundaries, use the installed CLI. This example uses the excluded smoke window. The caller must verify the token identity and local feed timing.

```bash
python -m rigorml trading history response.json --start 1796083200 --cutoff 1796083830 --width 300
```
