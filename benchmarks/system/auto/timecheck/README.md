# What did the short screen miss?

[Use the diagnostic](../../../../TIMECHECK.md) · [Initial protocol](PROTOCOL.md) · [Replication](TRANSFER.md) · [Stronger controls](STRESS.md)

**Preserve a seasonally aligned baseline before deciding whether a filter helps.** In Seoul a boosted model using only target history reached RMSE 345.25. Adding weather and a state filter raised it to 366.28. In Beijing a pressure filter initially looked useful. Most of the gain beyond the stronger seasonal reference was already available from pressure lags.

## Open a report without training

From the repository root, render the committed Beijing example locally with Python. Use `--lang ru` for Russian. Expand each contrast to see which periods or regimes disagree. The local view covers this series. The five-series stress test below uses a larger adjustment family.

```bash
python -m rigorml auto time-report benchmarks/system/auto/timecheck/replication.json temperature.html \
  --expect fc8cfabc59872f7ad77ef7aa1a653bb5f43ad6a2de98fd13e4b750aead984474
```

## First four series

Each row asks for a prediction six ticks ahead using observations through the current tick. The second quarter ranked six changes to a short or long autoregression. Both controls and all changes then ran on two later periods, with a new expanding fit at each boundary. No early shortlist determined which models got measured.

| Task | Later origins | Short control | Long control | Best long recipe in hindsight | Its RMSE | Cost of short top two |
|---|---:|---:|---:|---|---:|---:|
| ETTh1 | 8,698 | 1.52895 | 1.49043 | Volatility interaction | 1.48699 | 0% |
| ETTh2 | 8,698 | 2.96718 | 2.84330 | Haar | 2.84185 | 0.0512% |
| Seoul | 4,368 | 572.138 | 503.368 | Haar | 499.811 | 0.7116% |
| Appliances | 9,857 | 84.0373 | 83.9365 | Haar | 83.9133 | 0.0277% |

RMSE pools all later rows within each series. The last column compares the best possible survivor with the best long-context recipe. Keep both controls and two long variants selected by their short-context ranking. The shortlist missed three winners. Ranking with a long context missed one, on Appliances. The 0.1% materiality threshold was considered **after** this comparison.

A shortlist has an optimistic ceiling. The actual choices from the second quarter gave the following later RMSE.

| Task | Early short pick | RMSE | Early long pick | RMSE |
|---|---|---:|---|---:|
| ETTh1 | Control | 1.52895 | Control | 1.49043 |
| ETTh2 | Phase | 2.96733 | Control | 2.84330 |
| Seoul | Regime | 516.153 | Regime | 512.959 |
| Appliances | Regime | 83.8370 | Lags | 84.1396 |

Only the **long control on ETTh2** passed after adjustment across 52 contrasts. Its two period gains were 0.1490 and 0.1022 RMSE, with adjusted p = 0.0127. In Seoul, Haar gained 7.0434 and just 0.0142 over the long reference. It lost 11.91 and 13.92 on the low-volatility slices. The phase of the daily component in Seoul moved only about 0.01 radians. That stability did not establish incremental forecast value.

These archives are retrospective. The two transformers share a source. Four series cannot establish a general pruning policy. [Full per-fold results and tests](results.json) include slice sizes, elapsed times, errors, permutation checks and prediction hashes.

## A fifth series with a separate prefix

After the first four, freeze the protocol for hourly temperature in Beijing. Extract 21,912 initial observations, record the pilot receipt, then supply all 43,824 rows. Check the original implementation, input prefix, initial shortlist and 14 prediction hashes before scoring later periods. The result is a chronological replication on a public archive. The source is not a blind leaderboard.

| Measurement on 21,900 later origins | Short | Long |
|---|---:|---:|
| Target history and harmonics | 2.649865 | 2.515217 |
| Early choice, the pressure state filter | 2.607201 | 2.457453 |

Both early rankings kept the later winner. Long history alone gained 0.13573 and 0.13361 against short history, adjusted p = 0.00159. Adding pressure through the filter gained 0.04074 and 0.07452 over long history, adjusted p = 0.01025 across the 13 primary comparisons. Both late periods beat their block-shuffled fits. This last result measures access to pressure **and** the transformation together.

[Retained pilot](pilot.json) · [Full replay](replication.json). These are the replay artifacts for the distributed implementation. The original pilot was frozen before the fifth evaluation. After improving the command we regenerated both files, checking the same predictions, scores and choices. Exact receipts depend on code, environment and elapsed time.

## Sensitivity after inspecting results

A stronger reference uses the same hour as the future target on seven earlier days, recent values, trend and harmonics. Compare it to direct measurements, then add a state filter on top. The delayed arm uses the full source plus filter design shifted back one cycle, relative to target-only history. The full comparison used 80 new fits on the same later rows.

| Series | Model | History | + Direct input | + State filter | Delayed source and filter |
|---|---|---:|---:|---:|---:|
| ETTh1 | Ridge | 1.46801 | 1.46991 | 1.47625 | 1.48238 |
| ETTh1 | Boost | 1.62587 | 1.61041 | 1.67950 | 1.64743 |
| ETTh2 | Ridge | 2.82450 | 2.82562 | 2.82607 | 2.82857 |
| ETTh2 | Boost | 3.10950 | 3.10800 | 3.16778 | 3.13349 |
| Seoul | Ridge | 427.644 | 429.983 | 435.396 | 439.707 |
| Seoul | Boost | 345.252 | 361.674 | 366.283 | 359.372 |
| Appliances | Ridge | 82.1374 | 82.4293 | 82.5635 | 82.4250 |
| Appliances | Boost | 82.6607 | 82.7398 | 83.6124 | 85.1771 |
| Beijing | Ridge | 2.48636 | 2.43653 | 2.43000 | 2.47323 |
| Beijing | Boost | 2.50646 | 2.48281 | 2.47196 | 2.50596 |

The incremental filter gain for Beijing Ridge fell to about 0.27% and failed the 30-way Holm check. The only contrast surviving that adjustment was delayed pressure against target-only history on Beijing Ridge (p = 0.00732). Direct pressure still had lower pooled error. This gives no reason to delay a feed deliberately. The per-task CLI adjusts its six local checks separately. Use the [joint 30-contrast table](stress.json) when interpreting the five-series exploration. No earlier period is counted again as independent confirmation.

Inference assumes approximately independent and symmetric sums of paired squared-loss differences by block. A shift or long memory can undermine the test. See the [forecast comparison discussion](https://eprints.whiterose.ac.uk/id/eprint/219234/1/2409.12662v1.pdf) and the [time-series evaluation guide](https://otexts.com/fpptr/tscv.html).

## Controls and cost

[Simulation log](controls.jsonl) · [Generator](controls.py). Across 20 seeds, the forward signed lag, reverse orientation, nonlinear amplitude lag and sign change were each detected 20 times. Reverse, independent white-noise and independent persistent inputs produced no passing augmented forecasts. Maximum phase drift error was below 0.009 radians. The optional equilibrium screen flagged 18 shared random walks, no independent ones and no broken-slope pairs. Two shared cases failed the input checks. These are implementation exercises with known mechanisms. Twenty seeds cannot establish a general false-positive rate.

One local CPU thread per run, same two-second allowance per fit. Actual costs vary. The archived replay used under 27 ms per primary fit including its feature preparation and under 650 ms with the stronger controls. The original four-series panel took 3.15 seconds including startup on the test Mac. Forecast verification matched 210 main prediction vectors across all five series. The separate sensitivity replay reproduced 80 errors. Filters use trailing observations only. The state model has decaying memory and the short variant is not strictly truncated.

## Sources and replay

Use the original files locally. The repository provides aggregate results and checksums. The [four-series reader](replay.py) and [Beijing reader](beijing.py) verify the source hashes.

- [Zhou et al., ETT](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small), [license](https://github.com/zhouhaoyi/ETDataset/blob/main/LICENSE). Save the unmodified hourly transformer CSVs as `ETTh1.csv` and `ETTh2.csv`. Use HUFL to forecast OT.
- [Easwaramoorthy, Seoul Bike Sharing Demand](https://doi.org/10.24432/C5F62R), CC BY 4.0. Save [the UCI archive](https://archive.ics.uci.edu/static/public/560/seoul+bike+sharing+demand.zip) as `seoul.zip`. Use recorded temperature to forecast counts.
- [Candanedo, Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G), CC BY 4.0. Save [the UCI archive](https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip) as `appliances.zip`. Use T1 to forecast consumption six ten-minute intervals ahead.
- [Chen, Beijing PM2.5](https://doi.org/10.24432/C5JS49), CC BY 4.0. Save [the UCI archive](https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip) as `beijing.zip`. Use pressure to forecast temperature. Exclude the incomplete particulate matter column.

From the checkout, place the five files in a private directory. Use a fresh output directory and keep it outside version control. The optional dependencies are for the integrated-pair controls.

```bash
python -m pip install -r ml_system/requirements.txt -r ml_system/auto/time-requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=.rigorml-runs/timecheck
mkdir -p "$d"
# Put the five original files in "$d" before running the panel.
python -m benchmarks.system.auto.timecheck.replay "$d" "$d/results.json"
python -m benchmarks.system.auto.timecheck.controls "$d/controls.jsonl"
python -m benchmarks.system.auto.timecheck.beijing "$d/beijing.zip" "$d/early.csv"
python -m rigorml auto timecheck "$d/early.csv" "$d/pilot.json" \
  --tick tick --source PRES --target TEMP --period 24 --horizon 6 --pilot-only --stress
```

Record the printed hash separately. Replace `RECEIPT` below with the value from your pilot.

```bash
python -m benchmarks.system.auto.timecheck.beijing "$d/beijing.zip" "$d/full.csv" --full
python -m rigorml auto timecheck "$d/full.csv" "$d/later.json" \
  --tick tick --source PRES --target TEMP --period 24 --horizon 6 --stress \
  --frozen "$d/pilot.json" --expect RECEIPT
python -m benchmarks.system.auto.timecheck.stress "$d" "$d/stress.json"
```
