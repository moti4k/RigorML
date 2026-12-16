# Can an observation window overflow?

The [corrected paper](https://arxiv.org/abs/2607.02823v4) warns that disappearing from a recent-token list does not identify on-chain graduation. Of 860,194 records in [Arati Kamat's RED-PUMP-2026](https://doi.org/10.5281/zenodo.20633486) there are 1,651 recorded graduations, 831,424 timeouts and 27,119 missing outcomes. Two first-observation lags are negative. 21,249 exceed two minutes.

We asked a narrower question using only receipt times. Will at least 50 more records appear over the next two minutes? The [plan](PROTOCOL.md) separates 12,942 training decisions from 9,347 evaluation decisions by a day. There were 1,783 positive evaluation windows. Lower Brier is better.

| Constant | Poisson | Rate linear | Batch linear | Rate tree | Batch tree | Blend |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| .155523 | .127025 | .118504 | .130138 | .110069 | .158707 | .140264 |

Adding cadence to the tree hurt on all 13 days. The decrease in loss was −.048638 with interval [−.069222, −.028363]. The first three days had a different collection rhythm. Excluding them brought the batch tree to .112777. The [ablation](ABLATION.md) implicated time since last receipt. Adding that alone gave .150185, removing it from the batch tree gave .109038.

A [follow-up](TRANSFER.md) selected spans between arrivals on three forward validation folds for both sources. Scores were .110137 versus .110069 here and .248427 versus .251088 on 261 decisions over nine hours of [Marketlens prints](../event_depth/README.md) with threshold 1,000. Both intervals for improvement include zero. Keep the rate control. These are familiar archives. No inference about unobserved tokens, execution or profit follows.

## Use your own observed stream

Supply a CSV with one integer receipt_ms per record. Equal timestamps are valid. Verify continuous collection including periods with no arrivals. Example configuration in UTC milliseconds with a one-block gap:

```json
{"start_ms":1781485200000,"unit":"hour","fit_blocks":13,"test_blocks":9,"capacity":1000,"covered_from_ms":1781481600000,"covered_through_ms":1781567999999}
```

```bash
python -m rigorml auto overflow times.csv config.json choices.json
python -m rigorml auto overflow times.csv config.json choices.json --audit RECEIPT
```

Replace RECEIPT with the printed digest. To repeat the studies use [this reconstruction](https://huggingface.co/datasets/AratiKamat/red-pump-2026/blob/da89efe9441ce4ac5dd07d6459b0b54967bb7d0f/reconstructed_mint_observation_windows_v1.parquet) and the Marketlens trades file. Install NumPy, scikit-learn and PyArrow. Run each command a second time with its own appended `--audit SHA256` to compare with [initial scores](results.json) and [exploratory transfer](transfer.json).

```bash
python -m benchmarks.system.auto.launch_clock.study FILE.parquet lock.json
python -m benchmarks.system.auto.launch_clock.transfer FILE.parquet trades.parquet both.json
```
