# Sources for the 12-task pilot

The [registry](pilot-sources.json) identifies 12 datasets from the UCI Machine Learning Repository. Each entry gives the source page, DOI, download URL, terms, task brief, target, metric, row count and SHA-256 digests of the original bytes and prepared CSV. UCI URLs can change in place. The hashes identify the exact releases used here.

## Rebuild privately

From the checkout, use Python 3.12 and pandas 2.3.3 as pinned in [the system requirements](../../ml_system/requirements.txt).

```bash
work=$(mktemp -d)
python -m benchmarks.system.pilot_sources "$work/pilot_data" --cache "$work/raw"
```

The [loader](pilot_sources.py) fetches 4,833,730 bytes without an account. Omit `--cache` to keep only the prepared files. An existing complete cache supports offline replay. The loader checks both digests, refuses to replace conflicting files and writes `manifest.json` after all 12 CSVs pass validation. The manifest contains the registry fields, relative CSV names and explicit nulls for unused split and text keys.

Keep the tables, source files and manifest outside the checkout and out of the model workspace. They contain labels or identify the public sources. Partition before exposing development examples. Withhold the registry, loader, this page, source order and original row numbers from agents in a blind run. Exclude the target and any group or time column from features. Keep each group or date intact across all boundaries. Use earlier dates for fitting. The remaining cases use row splits. Non-temporal rows have a deterministic hash order to break source ordering by label.

## Credits and transformations

All 12 linked source pages list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CLINC150 archive has a separate notice described below. Keep attribution, source links, license notices and a description of changes with any permitted redistribution.

| Case | Rows | Source and credit | Prepared task |
| --- | ---: | --- | --- |
| fruit | 900 | [Raisin](https://archive.ics.uci.edu/dataset/850/raisin), Çinar, Koklu and Tasdemir | Classify two varieties from seven shape measurements. |
| rooms | 2,000 | [Wireless Indoor Localization](https://archive.ics.uci.edu/dataset/422/wireless+indoor+localization), Bhatt | Recognize four rooms from seven signal readings. |
| printing | 539 | [Cylinder Bands](https://archive.ics.uci.edu/dataset/32/cylinder+bands), Evans | Drop incomplete labels or job keys, customer, cylinder number, date and two constant settings. Normalize setting case. Group by 261 recoded jobs. |
| sounds | 2,117 | [Anuran Calls](https://archive.ics.uci.edu/dataset/406/anuran+calls+mfccs), Colonna, Nakamura, Cristo and Gordo | Keep two well-represented families, up to 60 syllables per recording by hash order. Exclude genus and species. Group by 50 recordings. |
| glyphs | 1,593 | [Semeion Handwritten Digit](https://archive.ics.uci.edu/dataset/178/semeion+handwritten+digit), Tattile and Semeion Research Center | Convert ten indicators to one digit. Keep 256 binary pixels in row order, shape 16 × 16. |
| requests | 1,000 | [CLINC150](https://archive.ics.uci.edu/dataset/570/clinc150), [Larson et al.](https://aclanthology.org/D19-1131/) | Use only the training partition of `data_full.json` and ten food and measurement intents. |
| abstracts | 1,104 | [Inflation Research Abstracts Classification](https://archive.ics.uci.edu/dataset/1125/inflation+research+abstracts+classification), [Gonzalez](https://doi.org/10.25115/3g2qqj59) | Remove paper identifiers. Classify use of machine learning from the abstract alone. |
| motor | 557 | [Synchronous Machine](https://archive.ics.uci.edu/dataset/607/synchronous+machine+data+set) | Keep load current and power factor. Remove the target offset and redundant error column. Convert decimal commas. |
| hulls | 308 | [Yacht Hydrodynamics](https://archive.ics.uci.edu/dataset/243/yacht+hydrodynamics), Gerritsma, Onnink and Versluis | Group the 14 speed measurements for each of 22 designs by the five geometry values. |
| posts | 486 | [Facebook Metrics](https://archive.ics.uci.edu/dataset/368/facebook+metrics), Moro, Rita and Vala | Keep seven page and publication fields, excluding all later engagement metrics. Remove every repeated input combination. |
| effluent | 522 | [Water Treatment Plant](https://archive.ics.uci.edu/dataset/106/water+treatment+plant), Poch | Sort dated readings. Use 22 upstream measurements to estimate same-day outlet solids when observed. Remove other outputs and performance ratios. |
| temperature | 2,593 | [Bias correction of numerical prediction model temperature forecast](https://archive.ics.uci.edu/dataset/514/bias+correction+of+numerical+prediction+model+temperature+forecast) | Take every third distinct issue date from the first, retaining observed next-day maxima. Exclude summary rows, station ID, solar radiation and next-day minimum. Keep all sites on each of 104 dates together. |

Both text cases drop all copies of repeated texts after case folding and removing punctuation, whitespace and underscores for comparison. Retained texts preserve the original wording. The CLINC150 file `clinc150_uci/LICENSE` and the [authors' license](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE) specify [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The registry records both versions.

## Limits on interpretation

A search of [historical tasks](../../TESTED_TASKS.md) and existing system benchmark files found no prior use under these dataset names or UCI links. Earlier panels included other digit, acoustic and text datasets. Public data may be recognizable from the task or features and may have appeared in pretraining or other work. The curator inspected raw records, label support, duplicate patterns and source descriptions. No pilot models were fitted to select sources.

This convenience sample favors small downloadable datasets with documented terms, adequate class counts and simple CSV representations. It contains seven classification tasks and five regressions, with 13,719 rows in total. Recordings, jobs, designs and dates provide fewer independent units than the row counts suggest. Digit writers cannot be separated from the available metadata. The publication fields assume the promotion decision and page size are known at posting. Temporal cases assume the upstream or forecast inputs are available at the stated decision time. The files do not establish actual release times. Results apply to these tasks and these sampling choices.

## Matched panel on Challenge v9b49efd

[Driver](lab_legacy.py) · [Panel metrics](lab-legacy.json) · [Archived engine](https://github.com/moti4k/RigorML/tree/9b49efdfa95c30c31667510c1735af84414a0149/ml_system)

The archived Challenge engine accepts an initial script and user proposals. This comparison supplies a fixed menu from that revision's recipe bank. It measures the old decision rule on these tasks under this menu. It cannot establish how a human or autonomous agent would have proposed alternatives.

Run the commands below from a checkout containing the legacy commit on Linux with Bubblewrap and a writable private `/tmp`. The loader above prepares `$work/pilot_data`. Use the same session and an environment with the Python and package versions recorded in the metrics file.

```bash
revision=9b49efdfa95c30c31667510c1735af84414a0149
archive=$(mktemp -d /tmp/rigorml-legacy-XXXXXXXX)
git archive "$revision" | tar -xf - -C "$archive"
cp benchmarks/system/lab_legacy.py "$archive/benchmarks/system/"
(
  cd "$archive" || exit 1
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -m benchmarks.system.lab_legacy "$work/pilot_data" train --workers 5 &&
  python -m benchmarks.system.lab_legacy "$work/pilot_data" audit --workers 5
)
```

Only the driver is added. It checks all archived Python files under `ml_system`, the input manifest and each CSV by SHA-256. The outer Bubblewrap namespace hides other panels in `/tmp`. The archived strict Linux worker masks this run and the input files, probes those restrictions and isolates its network. Use trusted code. These checks cover known paths, and host files outside the masked locations may still be visible.

- Run all 12 cases at seeds 42, 112 and 1121. Use the specified group or time key where present and row splits elsewhere. Keep a zero gap, three development folds, zero margin, at least eight confirmation units, seven consecutive time keys per block and a maximum of 16 fits per panel.
- Start with `linear_onehot` on tables including pixels, or `text_word_only` on text. Each original script calls the archived `build`. Try `extra_trees_ordinal` and `hist_ordinal` on tables and add `hist_frequency` when categorical features make it compatible. Try `text_word`, `text_char_stable` and `text_word_char` on text. Each arm costs four fits.
- Call `nominate` to recheck development predictions. Freeze the best single arm by pooled out-of-fold metric over the control and challengers before `decide`. Exact ties prefer the control, then lexicographic arm name. This separate rule omits the fold majority and confirmation tests. Challenge retains its own original nomination and paired confirmation policy.
- Lock all 36 decisions and single-arm choices before opening any audit set. Call `audit` for the official choice and control. Reuse those predictions if the single arm matches either, otherwise predict once with its frozen development model. No refit uses confirmation or audit rows.
- Recompute accuracy, mean negative log probability or root mean squared error directly from the original CSV audit labels and predictions. Check both official scores at absolute and relative tolerances of `1e-12`. The private `run/lab-legacy.json` contains panel metrics, model choices and digests. Prediction digests cover row-major little-endian float64 bytes.

All 36 panels completed with 120 arms and 480 charged fits. The rescore matched the official scores in every panel. The confirmation sample for `hulls` contains four designs. For `temperature` it contains 19 dates in three blocks. Both fall below the eight-unit minimum, so the archived policy retained the control for all six of those panels.

The three seeds reuse source data. Chronological audit periods are identical across seeds. Aggregate across seeds within a source before comparing sources. The single-arm scores also depend on this exact menu and split.
