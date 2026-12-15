# When does disagreement help a forecast?

An interaction from a [materials regression experiment](../README.md) suggested a question about forecasting. When two forecasts disagree, does the disagreement mean less if historical counts are unstable or recent forecast errors are large?

We tested the idea on 58 Melbourne pedestrian count series. Adding the interaction to a linear model helped on average at both delays. At the longer delay it still **lost to a simple average on 36 of 58 series**. Keep the simple alternative in the comparison.

[Design](PROTOCOL.md) · [Correction to label availability](AMENDMENT.md) · [Code](transfer.py) · [Per-series errors and choices](results.json)

## Results

A positive number is the mean percentage reduction in RMSLE. We computed the percentage separately for each series, then gave each series equal weight. The last three columns count series.

| Comparison | Delay in observations | Mean | Median | Better | Tied | Worse |
|---|---:|---:|---:|---:|---:|---:|
| Damped interaction vs linear | 1 | 0.871% | 0.347% | 46 | 0 | 12 |
| Damped interaction vs linear | 24 | 0.194% | 0.065% | 36 | 0 | 22 |
| Eight choices vs five | 1 | 1.281% | 0.000% | 23 | 28 | 7 |
| Eight choices vs five | 24 | 1.260% | 0.000% | 15 | 40 | 3 |

**How to read this.** The first comparison tests a feature. The second tests a choice made using earlier observations. Most series at the longer delay ended up with the same model. The expanded search fits three additional regressions. It measures the value of those choices without a matched compute budget. These scores say nothing about comparative agent performance.

## The experiment

The two forecasts are a seasonal median and that median adjusted by the latest available deviation, rescaled to the current seasonal level. Work in log1p counts. The linear model corrects their average using that average, their signed difference `d`, the spread `s` of four past same-phase log counts and the recent mean absolute log error `v` of the seasonal baseline. Each signal is standardized on training observations. The new feature is

```text
clip(d × s, −8, 8) / ((1 + s²) × (1 + v²))
```

Damping depends on distance from each training mean, so unusually low values are also attenuated. The five controls include the seasonal median, two ways to carry forward the latest deviation, the simple mean, and the linear correction. The expanded menu adds the product, one denominator and both denominators. Each series has its own fit and model choice.

For each qualifying series use the last 52 blocks of 168 observations, with six for warm-up, 30 for fitting, eight for selection and eight for evaluation. At prediction index b the simulation releases the label for b − delay immediately before the decision. Cut both fitting and selection at their last available label. Forecasts update as outcomes arrive. A [regression test](../../../tests/test_temporal_transfer.py) changes unreleased labels on both boundaries. The original 24-step run leaked 23 labels across each boundary. After the repair the estimated menu gain dropped from 1.84% to 1.26%. All one-step results were unchanged. The repair reused these observations.

**Limits.** Differences in series lengths even at equal start times rule out assuming a shared calendar from this file. We use observation order. The median of series means fell from 403 to 172 between selection and test. We cannot identify the cause. The series share one city. A new domain with actual release timestamps would be a stronger check. The comparison against the simple average alone was a follow-up diagnostic.

## Related methods

[FFORMA](https://otext.robjhyndman.com/publications/fforma/) learns combination weights from features across series. [Ensemble model output statistics](https://sites.stat.washington.edu/MURI/PDF/gneiting2005.pdf) uses ensemble variation to calibrate uncertainty. Here historical spread modifies a point prediction within a single series. The [forecast combination puzzle](https://www.sciencedirect.com/science/article/pii/S0169207016000327) motivates keeping a simple average when fitting weights may add variance. These connections motivate controls and do not establish priority for the interaction.

## Reproduce

Use the repository's Python environment with NumPy and pandas. Run from the repository root in a fresh output directory. The script checks the archive digest before reading it.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(mktemp -d)"
curl -fLsS https://zenodo.org/records/4656626/files/pedestrian_counts_dataset.zip -o counts.zip
python -m benchmarks.system.auto.synthesis.temporal.transfer
```

Data from [Godahewa, Bergmeir and Webb, Melbourne Pedestrian Counts, version 3](https://doi.org/10.5281/zenodo.4656626), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), originally from the City of Melbourne. We selected fixed-length tails and report derived summaries. The data archive is separate.
