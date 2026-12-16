# Which history does this forecast need?

[Русский](TIMECHECK.ru.md) · [Results and reproduction](benchmarks/system/auto/timecheck/README.md) · [Planning a fair early stop](FIDELITY.md)

A cheap screen can change the question. On four archived series, choosing two augmentations from short histories excluded the later long-context winner three times. Only one of those misses cost more than 0.1% of the best later RMSE. Measure how much the ranking matters before spending more.

Use `auto timecheck` for one numerical input and one target observed on the **same regular clock**. At the close of tick *t*, you must already know both *x[t]* and *y[t]*. Forecast *y[t+h]*. Use a development window only. Keep the final audit elsewhere.

- Choose a meaningful cycle in observations, for example 24 hourly observations per day. Give the actual integer ticks in increasing order. Missing, irregular and repeated ticks are rejected. Preserve the original time grid. Never erase a missing interval by renumbering.
- Use as-of observations. For delayed publications, irregular events, multiple entities or a different loss, use the [native evaluator](OPEN.md) with the appropriate clock. The [source pilot](SOURCES.md#measure-a-source) can distinguish event time from receipt time. Never use an aligned future outcome as a feature.
- Provide 4 to 512 ticks per cycle, a horizon between one tick and one cycle, and at most 200,000 rows. The first quarter needs at least seven cycles plus the horizon and 256 fitting observations. Shorter windows can still leave too few evaluation blocks for a test.

## Start with a separate prefix

For a planned series of N rows, set q to the integer part of N divided by four. Supply **only the first 2q rows** in a separate CSV. The last period gets any remainder. Run from the checkout with the [core environment](README.md#run-a-real-experiment). Use an unused path for each report.

```bash
python -m rigorml auto timecheck early.csv pilot.json \
  --tick tick --source pressure --target temperature \
  --horizon 6 --period 24 --pilot-only --stress
```

Record the printed `receipt` outside the run folder. Review the shortlists and lock your experiment before opening the later periods. Provide a CSV with the exact prefix followed by the remaining observations. Replace `RECEIPT` below.

```bash
python -m rigorml auto timecheck full.csv later.json \
  --tick tick --source pressure --target temperature \
  --horizon 6 --period 24 --stress --frozen pilot.json --expect RECEIPT
```

The check binds parsed ticks and values, settings, column names, implementation files, library versions, pilot predictions and shortlists. Exact hashes may change across numerical backends. Use the original environment when that happens. A single retrospective pass without the freeze options also works. It provides weaker evidence of what was decided before inspection.

## Read a local report

Use the receipt printed by the command that wrote the input JSON. You can render either the pilot or the full study. The HTML has no scripts or network dependencies. Expand a contrast to inspect the two periods by frequency band and volatility. Raw values, input names and paths stay out of the viewer. Keep the aggregate results private if they are sensitive.

```bash
python -m rigorml auto time-report later.json later.html --expect LATER_RECEIPT
```

[Try the archived example](benchmarks/system/auto/timecheck/README.md#open-a-report-without-training) without downloading any datasets.

## What to read first

| Report field | How to use it |
|---|---|
| `transfer.short_pick_rmse`, `long_pick_rmse` | Compare the methods actually selected using the second quarter. Lower is better. |
| `short_regret`, `long_regret` inside `transfer` | Fractional loss from retaining both controls and only two long augmentations suggested by the early ranking. This is a retrospective best-survivor comparison. A zero value can coexist with a missed winner if the short control beats all long recipes. |
| `folds` | Check zero-based inclusive ranges, last known label, origin count, model costs, prediction hashes and raw scores. Model and scaler freeze at the start of each evaluation period. Observed values keep arriving within the period. |
| `contrasts` | A positive gain means a decrease in RMSE. Inspect both periods and the block-shuffled training control. `within_series` covers the 13 primary pairs of a single run. Recompute the adjustment over the complete family for multiple series. |
| `folds[].comparisons[].slices` | Compare high and low volatility and strong and weak frequency-band activity. Check row counts. Slice differences are descriptive. |
| `stress` | A separate sensitivity panel with a stronger seasonal reference, direct input lags, a filter added on top of them and a one-cycle source delay. Six comparisons have their own adjustment. |
| `overrun` | At least one fit exceeded the specified allowance. `--seconds` measures this per candidate including shared feature preparation. It never kills work. Review the total elapsed time, negative controls and diagnostics separately. |

The pilot fits on the first quarter and ranks on the second. The other fits expand at the next two boundaries. Every training label precedes its evaluation period. Forecast windows never cross an evaluation boundary. The short regression uses recent target readings and two pairs of cycle harmonics. The long version adds target lags at one, two and seven cycles and trailing means. Both get six independent changes. The state filter uses a decay scale and retains older information. A short scale is not a hard window.

**Attribution matters.** A winning state filter against a target-only reference can just be a useful extra measurement. Add `--stress` on both calls to test that explanation. It runs only in the later replay. It adds 16 fits using standardized Ridge and histogram boosting on like-for-like rows, with all of the latest 25 target values, seven seasonal lags aligned to the forecast hour and extra harmonics. Compare the filter **against direct input lags**. A successful delayed control alone cannot establish that delay helps.

## Boundaries of the evidence

Discovery uses the first quarter. Freeze a spectral peak and lags on its first half and inspect them on its second. The cross-spectrum uses [SciPy's phase convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.csd.html). Phase wraps by one cycle and is unstable at low coherence. The rank checks use circular shifts and require approximate shift invariance. A scan over interior block boundaries tests for a change in directional association under exchangeable blocks. Holm adjusts the two lag tests and this scan together. Treat them as leads.

Optional `--i1` requires `python -m pip install -r ml_system/auto/time-requirements.txt` and **independent justification** for two integrated levels. The [Engle–Granger check](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.coint.html) uses a constant and four fixed lags in two windows, with an additional first-window slope stability check. Unit-root non-rejection cannot establish the premise. Gaps, degeneracy and structural breaks can defeat the diagnostic.

For forecasts the primary tests use squared loss differences, 8,191 common sign draws over full blocks and at least 12 blocks at each of two scales. Taking the largest p over scales and both later periods requires replication. A few correlated blocks, asymmetry or changing distributions can invalidate the sign test. Keep estimates descriptive when its assumptions are doubtful. See [the registered comparison](benchmarks/system/auto/timecheck/PROTOCOL.md) and [time-series cross-validation](https://otexts.com/fpptr/tscv.html). No output establishes causality or automatically changes a user's deployment.
