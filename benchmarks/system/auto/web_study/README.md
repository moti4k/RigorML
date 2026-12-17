# Which sources changed the classifier we shipped?

[Run a web investigation](../../../../skills/ml-research/references/web.md) · [Protocol](protocol.md) · [Primary reading and critique](read.md) · [Frozen choices](decisions.json) · [All scores](scores.json) · [Source removal](sensitivity.json)

On eight small classification tasks, the largest gain came from reading a comparative study and its critique and testing a radial SVM. Counting method mentions was less useful. This is a retrospective experiment on public tasks. It compares specific ways of filling two search slots. It does not compare agents, establish general superiority or evaluate a complete researcher's reasoning.

| Candidate source | Mean balanced accuracy | Change in percentage points | Tasks won / tied / lost |
| --- | ---: | ---: | ---: |
| Fixed logistic, forest, neighbors | 90.80% | — | — |
| Core PMLR title index | 90.86% | +0.06 | 2 / 6 / 0 |
| Expanded PMLR index | 90.80% | 0.00 | 0 / 8 / 0 |
| Expanded plus four web services | 91.45% | +0.64 | 3 / 5 / 0 |
| Same snapshot with source weighting | 91.45% | +0.64 | 3 / 5 / 0 |
| Reading-informed logistic, forest, radial SVM | 91.86% | +1.06 | 5 / 3 / 0 |

Differences use unrounded scores. One vote per dataset after averaging five splits. The paired 95% bootstrap intervals for web and reading relative to the reference were approximately +0.003 to +1.67 and +0.29 to +2.05 percentage points. Eight historical tasks offer limited precision. Intervals describe sampling across these tasks, without adjustment for multiple comparisons, dependencies between tasks or prior exposure.

## What moved the decision?

Across 32 service calls, 20 returned leads, seven were empty and five GitHub lookups returned HTTP 403. The experiment retained those failures and used the available results. There were 209 returned rows across the eight queries. Direct matches in the local indexes used 10,448 and 31,233 indexed entries respectively as the search universe. Most titles provided no explicit algorithm signal. Source weighting produced the same ordered panels as the unweighted web route. This provides no evidence of an advantage from weighting.

One [Cross Validated question](https://stats.stackexchange.com/questions/172556/using-the-svm-for-sound-classification) mentioned an SVM. That single vote changed the Sonar panel. Inner validation selected the radial SVM on five splits. The mean held score for Sonar rose from 82.02% to 86.13%. A [post-hoc check](sensitivity.py) removes each provider in turn and reuses a score only if the resulting ordered panel was actually run for that task. Removing Cross Validated dropped the web mean to 90.93%, erasing about 80% of its gain. Removing the GitHub results caused no change here. A question was useful for discovery. The real measurement came from the matched fits.

The expanded index frequently fell back to the fixed tie order. Additional terms can displace useful titles. A generic popularity rule also misses techniques that appear only in the code or methods section. Inspect source content, seek contrary evidence, retain a strong independent reference and record where the decision hinges on a single lead.

## Inputs and costs

The [selector](propose.py) reads public topics, attributed title terms and service snapshots. The reference is fixed. The runner receives one manifest at a time and uses no web search. The scoring phase validates all prediction hashes before reading held labels. This relies on trusted processes and path separation. No credentials, full papers, downloaded datasets or raw responses are shipped. Provider records do not license reuse of underlying content.

The six arms made 240 panel selections and 2,400 fits including refits. Across tasks, fitting took about eight seconds for the reference. The web arm charged about 32 seconds including 22.5 seconds of provider calls. Both web variants charge the same snapshot time. The primary-source review was a shared manual step of roughly 34 seconds to identify and compare the reported findings and criticism. This was an abstract-level comparison. It is separate from the 7.5 seconds spent fitting that arm. Times are diagnostic, exclude environment setup, manual protocol design, data preparation and process startup, and are not an end-to-end speed comparison. All arms used an equal fit allowance. Automatic selection and training costs per task are recorded in the artifacts.

## Replay the fitted panels

Use the [scikit-learn toy collections](https://scikit-learn.org/stable/datasets/toy_dataset.html) and the original UCI ZIPs for [Seeds](https://archive.ics.uci.edu/dataset/236/seeds), [Glass](https://archive.ics.uci.edu/dataset/42/glass%2Bidentification), [Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere) and [Sonar](https://archive.ics.uci.edu/dataset/151/connectionist). The four additional UCI records specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit goes to [Charytanowicz et al.](https://doi.org/10.24432/C5H30K), [German](https://doi.org/10.24432/C5WW2P), [Sigillito et al.](https://doi.org/10.24432/C5W01B) and [Sejnowski and Gorman](https://doi.org/10.24432/C5T01Q) respectively. We encoded class labels, removed the Glass identifier and split the data for evaluation. See [archive hashes](archives.sha256). Keep the four archives under `archives/` named `236.zip`, `42.zip`, `52.zip` and `151.zip`. The run used Python 3.12 and scikit-learn 1.7.2. Run from the repository root with a new output directory.

```bash
study=benchmarks/system/auto/web_study
bash "$study/run.sh" archives "$study/decisions.json" rerun
python -m benchmarks.system.auto.web_study.sensitivity
```

Compare numeric scores with `scores.json`. File hashes include timings and will vary across runs. To refresh discovery, use one `research gather` snapshot per key in [topics.json](topics.json). Pass its public phrase to crossref, europepmc, github and stats with `--per-query 12`. Respect throttling across calls and store failures. Run `python -m benchmarks.system.auto.web_study.propose SNAPSHOT_ROOT` with a subfolder per task. New search results may differ. The frozen panels permit offline training replay independently of evolving services.
