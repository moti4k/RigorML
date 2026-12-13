# Testing an update on five additional sources

[Experimental plan](https://github.com/moti4k/superml/tree/040728c) · [Data correction](https://github.com/moti4k/superml/commit/a50c271) · [Source hashes](lab-wave-sources.json) · [Paired evidence](lab-wave.json) · [Main study](LAB-RESULTS.md)

**Decision · keep the previous version.** A proposed coordination rule helped two datasets, hurt two and tied one. The family mean of normalized improvements was −0.000041. The central 95% bootstrap interval was **[−0.00512, +0.00541]**. Its lower endpoint missed the prespecified +0.002 requirement. The rule also had to avoid a decline worse than −0.05 on any family and preserve an unrelated group's scores.

## Hypothesis and design

If development gains vary across folds, allocating the next trial to a mechanism that has helped on other datasets may generalize better. The updater used development results on three [prior cases](PILOT-SOURCES.md) only, namely fruit, rooms and motor. It proposed increasing the instability penalty from 0.50 to 0.75, prioritizing histogram boosting and a local kernel on follow-up trials, and reducing the component cap from three to two. This tests the bundle. It cannot identify which of those changes caused an individual result.

The runner registered the protocol and source identities before fitting. Only the ordinary row-split policy was eligible to change. Each side ran offline in contest mode with three folds and a 16-fit cap. The default control was additive. Both policies used the same seeds 301 and 797. No Codex vs Lab comparison is implied. Hulls was a previously known out-of-scope grouped check. The actual choice to keep the policy is recorded in a local replay registry.

| Public dataset | Rows | Metric | Parent | Candidate | Outcome |
|---|---:|---|---:|---:|---|
| [Seeds](https://archive.ics.uci.edu/dataset/236/seeds) | 210 | Accuracy ↑ | .951923 | .951923 | Tie |
| [Concrete Slump Test](https://archive.ics.uci.edu/dataset/182/concrete+slump+test) | 103 | RMSE ↓ | 8.647478 | 8.703487 | Loss |
| [Statlog Vehicle Silhouettes](https://archive.ics.uci.edu/dataset/149/statlog+vehicle+silhouettes) | 846 | Accuracy ↑ | .786730 | .772512 | Loss |
| [Climate Model Simulation Crashes](https://archive.ics.uci.edu/dataset/252/climate+model+simulation+crashes) | 540 | Log loss ↓ | .155690 | .153813 | Win |
| [Rice Cammeo and Osmancik](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik) | 3,810 | Log loss ↓ | .187132 | .186348 | Win |
| [Yacht Hydrodynamics](https://archive.ics.uci.edu/dataset/243/yacht+hydrodynamics), outside scope | 308 | RMSE ↓ | .966483 | .966483 | Unchanged |

Scores are means over seeds. The decision uses the mean within each source of the oriented difference divided by the sum of absolute scores, then 4,096 resamples of the five source means. Combining raw metrics would confound scale and direction. Only one seed changed in each non-tied family. The five additional datasets cover 5,509 rows. Both grain datasets use shape measurements, so even these five sources may overstate the diversity of the evidence.

## Source audit and recovery

The [loader](lab_wave.py) anonymizes column names, drops repeated numeric feature signatures and shuffles deterministically. It keeps seven concrete ingredients and the slump target, excluding the row identifier, flow and later strength. It omits study and run identifiers in climate. This is row interpolation. Vehicle images can share the same underlying vehicle, and simulation rows can share a study. The performance estimates apply to other observations under these sampling assumptions.

An initial download of the [vehicle CSV](https://archive.ics.uci.edu/static/public/149/data.csv) had one shifted row. At physical line 754 the final field was the number 204. The [nine original DAT files](https://archive.ics.uci.edu/static/public/149/statlog+vehicle+silhouettes.zip) in order agreed on the other 845 rows. They put 204 in the last feature column and `bus` in the label column. The missing-class check stopped the original series. The revised loader reads the nine original files and checks class support before training. No label was inferred from a model.

The correction was registered before evaluating the aggregate. The research proposal stayed byte-identical. Unaffected, complete run directories were reused after checking their input hashes, family, seed, model environment and saved decisions. The new registry disabled promotion. The interrupted run charged 400 fits. The corrected study accounted for 432 fits including 368 reused fits, giving **464** unique charges including the discarded vehicle work.

The original repository scan checked source names, UCI identifiers and historical task lists. It caught Auto MPG, Glass and HTRU2 in earlier panels and excluded them. The five retained sources had no matching earlier system run identified in that scan. Public data, previous competition work or model pretraining can still create familiarity. Treat these cases as exposed from now on.

All five source pages state [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credits include [Charytanowicz and colleagues](https://doi.org/10.24432/C5H30K), [Yeh](https://doi.org/10.24432/C5FG7D), [Mowforth and Shepherd](https://doi.org/10.24432/C5HG6N), [the climate simulation contributors](https://doi.org/10.24432/C5HG71) and [the Rice dataset contributors](https://doi.org/10.24432/C5MW4Z). No input tables are included here.

## Repeat the corrected study

Use an empty work directory and the Python environment described in [Lab](LAB.md). Training uses strict OS isolation.

```bash
work=$(mktemp -d)
python -m benchmarks.system.pilot_sources "$work/pilot" --cache "$work/raw-pilot"
python -m benchmarks.system.lab_wave "$work/wave" "$work/pilot" --cache "$work/raw-wave"
cmp "$work/wave/wave-sources.json" benchmarks/system/lab-wave-sources.json
python -m superml evolve run "$work/study" "$work/wave/protocol.json" --replay --jobs 4
python -m superml evolve status "$work/study"
python -m unittest benchmarks.system.tests.test_lab_wave
```

The test checks the published source digests, chain of policy versions, paired measurements, corrected budget accounting and family-level bootstrap. It runs offline.
