# Does activity move before contracts expire?

Use the four [scheduled exits and source notices](README.md). Compare the final 24 hours with the previous 24, then repeat two days earlier as a [placebo](PLACEBO.md). The [protocol](BASIS.md) fixes volumes in USDT and compares contemporaneous hourly prices. Spot turnover and its share of total turnover both rose in all four events versus two of four earlier. All four event share changes exceeded their earlier counterparts. Spot kept trading for 24 hours after every exit.

| Symbol | Spot share before → final | Median absolute basis in bp before → final |
| --- | --- | --- |
| WAVES | 5.39% → 7.77% | 4.17 → 11.44 |
| RNDR | 28.41% → 35.80% | 7.67 → 4.90 |
| FTM | 37.02% → 45.76% | 10.05 → 8.52 |
| EOS | 12.46% → 15.49% | 8.52 → 7.75 |

A rise in share can come from vanishing derivatives volume alone. Check both volumes and keep the disappearing instruments. Four selected events cannot establish trader migration, causal impact or realizable returns. The absolute basis widened in just one case.

After fetching the [derivative files](README.md), run the following to verify exchange digests and compare [event](basis.json) and [placebo](placebo.json) aggregates. Omit the fetch flag on replay.

```bash
python -m benchmarks.system.auto.expiry.basis contracts --fetch-spot
python -m benchmarks.system.auto.expiry.placebo contracts
```
