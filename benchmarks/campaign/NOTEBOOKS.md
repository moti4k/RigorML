# Read a notebook as a plan

[Investigation and paired runs](../system/INVESTIGATION.md) · [Research index](RESEARCH-INDEX.md) · [Source ledger](notebooks-c84.json) · [Reported effects](effects-c84.json)

Ask three different questions. **What does the code connect?** Inspect a path and its source locations. **What did the author say worked?** Read their comparison, including the evaluation population and failures. **Does it transfer?** Run a paired change on your own development folds.

## Browse the atlas

```bash
python -m rigorml atlas --out atlas.html
python -m rigorml atlas --contest house-prices-advanced-regression-techniques --out housing.html
```

Open the file in a browser. Use `--language ru` for Russian controls or switch languages on the page. The default file contains the 2,919 programs linked to ranked authors and 75 comparisons reported by teams, including [12 new comparisons](solutions/contrasts-2431.json). Search a method, toggle **With dependencies**, pin a program, then choose another one. The view separates shared methods from methods that occur only on one side. **Team reports** has a separate filter for positive and negative outcomes. Try `DART` and pin either report.

A competition export covers programs tagged to that competition, including authors outside the ranking sample. Repeat `--exclude` to remove protected sources before export. The file embeds derived records and works without a server or external assets. Links to the original material require a connection. A Kaggle link can download source text. Review it before considering any execution.

## Query with the CLI

```bash
python -m rigorml notebooks tfidf --track notebooks --direct --edges-only --limit 3
python -m rigorml notebooks --patterns --method features:tfidf --length 3 --limit 4
python -m rigorml notebooks --diagram ca61fa1d91f31e37
python -m rigorml notebooks --compare 0a33df7bcd8976b8 38f960c3467142f9
python -m rigorml effects DART --limit 2
python -m rigorml effects --direction worse --panel lb --limit 4
python -m rigorml measured interactions
```

These commands run offline from a checkout with the Python 3.12 standard library. Use `--methods` to see exact labels, `--show ID` for complete source positions and `--exclude contest-slug` for each protected competition. The [investigation workflow](../system/INVESTIGATION.md) connects these examples to a task, a development report, the proposed test and its result.

## How to inspect a path

In [Kaggle version 264069305](https://www.kaggle.com/kernels/scriptcontent/264069305/download), the stored statements connect the split to two uses of TF-IDF and then to a classifier. This diagram abbreviates six actual site-level edges in program `ca61fa1d91f31e37`.

```mermaid
flowchart LR
    S["Split · cell 17"] --> A["TF-IDF · 18/2"]
    S --> B["TF-IDF · 18/3"]
    A -. fitted transform .-> B
    A --> C["Logistic fit · 20/1"]
    B --> D["Prediction · 21/1"]
    C -. fitted model .-> D
```

The reverse ordering can suggest a useful audit. In [version 160930052](https://www.kaggle.com/kernels/scriptcontent/160930052/download) a TF-IDF result in cell 17 line 4 enters a holdout split at line 5. Find the vocabulary fit and inspect the permissible inputs before deciding whether this is leakage. In [version 381510846](https://www.kaggle.com/kernels/scriptcontent/381510846/download) a grouped split feeds scaling and logistic regression in cell 10. The tasks and data differ. Reproduce the split and fit-scope change on the same task to isolate its effect.

`--patterns` counts each normalized program once for each typed path. Adjacent steps must have different method labels. Three-step paths join at the exact same intermediate site. Repeated calls to a method at different positions cannot bridge a gap. The denominator includes eligible programs with no matching path. The full archive has **5,583 distinct three-site paths in 16,795 programs**. For TF-IDF, 2,705 programs contain a recognized call, 375 have a three-site path involving it and 53 contain the split → TF-IDF → logistic regression path with two explicit value transfers. Only three of 1,653 rolling-window records have a traced three-site path. Inspect the sources wherever coverage is sparse.

## What changed a score?

The [C51 source archive](meta-kaggle-writeups-c51.json) supplied 2,478 first posts from ranked entries. The rebuild checked the post identity and hashes of the raw and normalized text. The narrower [reviewed set](effects-c84.json) contains 63 comparisons from 47 top-ten writeups in 39 competitions. Each record links to the original post, control, intervention, normalized line range, span digest and caveat. The **91 panel outcomes** include 62 reported improvements, 15 regressions, 13 reports of no gain and one unclear direction. A single comparison can report both validation and leaderboard results. A missing result stays unknown. This selected sample cannot estimate success rates.

For example, the [winning team](https://www.kaggle.com/competitions/um-game-playing-strength-of-mcts-variants/discussion/549801) reported gains on both CV and the leaderboard with LightGBM DART, alongside a five- to tenfold training cost. The [seventh-place team](https://www.kaggle.com/competitions/um-game-playing-strength-of-mcts-variants/discussion/549617) reported improved validation and a leaderboard loss. A fair next experiment holds out games, keeps the time budget fixed and logs both development variation and external results. In [BirdCLEF 2025](https://www.kaggle.com/competitions/birdclef-2025/discussion/584015), smoothing behaved differently for a single model and an ensemble. Record the model it acts on.

These are attributed reports. The [paired experiments](../system/INVESTIGATION.md) have a separate source of truth. No direction is inferred from which team placed higher, how often an API appears or whether two notebooks use different approaches.

## Who and what was covered?

The [current combined coverage](STUDY.md#coverage-and-audit-trail) includes a separate C110 and C112 supplement with 388 new programs. The CLI uses the combined index. Counts below describe the reproducible C84 base.

### Original C84 release

[Meta Kaggle v2428](https://www.kaggle.com/datasets/kaggle/meta-kaggle/versions/2428) supplies two lists from `UserAchievements.CurrentRanking`. The **Competitions** and **Scripts** tracks each contribute 250 positions. Scripts covers notebooks and code. There are 478 unique authors after the 22 overlaps.

| Coverage | Competitions | Scripts | Distinct authors |
| --- | ---: | ---: | ---: |
| In the top 250 lists | 250 | 250 | 478 |
| At least one eligible public version | 198 | 221 | 397 |
| Analyzed Python by author ID | 193 | 211 | 383 |
| Weaker historical handle match | 81 | 44 | 115 |
| Either type of evidence | 195 | 212 | 386 |

Direct selection joins public current versions to competition tags by ID. It samples up to 24 per author and two per author per contest, ordered by votes and then version ID, drawing one slot per author before the next. Votes affect sampling only. The [status file](notebooks-c84-selection.jsonl.gz) records every selected version. Of 5,118 candidates, 704 were attempted. Three rate-limit responses halted the affected passes. Of the rest, 78 exceeded the size gate, 15 had no parseable Python and five were in other languages. The 603 usable files represent 600 distinct direct programs. **4,414 remain pending.** Public access and the two MiB limit bias the sample. No credentials or unapproved data downloads are needed to search the bundled evidence.

We separately scanned all 92,656 Python and notebook files in a [pinned code archive](https://github.com/sajedjalil/Data-Science-Pipeline-Detector/tree/d45eb220eb6a28da69b4781fbc18945e2cb47e21/dataset). At least one unit parsed in 91,630. The ledger records the other 1,026. Historical author links use unambiguous archive metadata and a public handle match. Handles can change. Use `--direct` to require the stronger ID linkage. **An author rank does not identify a notebook as a competition entry or establish its place.**

| After combining both sources | Programs | Competition tags |
| --- | ---: | ---: |
| Distinct normalized programs | 84,907 | 576 |
| Canonical notebook files | 75,886 | 572 |
| At least one recognized method | 71,371 | 546 |
| At least one traced relation | 39,442 | 464 |
| A relation across distinct methods | 32,670 | 440 |
| Linked to either ranking by ID or handle | 2,531 | 427 |
| Ranking link and a traced relation | 867 | 261 |

The parser records 1,200,501 method sites with 192 labels and 341,451 typed relations, including 149,510 explicit value transfers. Site coordinates include nested calls and traced operations. A declared component, the next step in a pipeline, and a passed value mean different things. These categories overlap. This version extends the C84 extraction in C89, keeping the same IDs. The separate older research index has at least 377 matching programs by URL or digest. Do not sum the two inventories.

## Limits and replay

- Static analysis reads code as data. A hit can be a heuristic name, an explicit call or a traced operation. The tracer resolves supported imports and recognizes specific call shapes. Dynamic execution, omitted cells, notebook execution order, magic cells, aliases, overloaded names and unobserved fit scopes limit inference. The programs have **not** been trained or scored as a corpus.
- The normalized digest includes parsed Python syntax and unparsed unit content. Markdown, outputs, ordinary comments in parsed code and source positions are excluded. Semantically equivalent rewrites can remain distinct. The cell number and line number are one-based, with cell zero for a script. Columns are zero-based UTF-8 byte offsets. Only the canonical file supplies exact positions. Related sources can have different line numbers.
- Exclusions cover known tags, matches and aliases in the earlier index. Supply all destination aliases explicitly. Unknown copies and prior model knowledge remain possible. Keep a separate solution-blind protocol when reporting a benchmark.
- The repository contains derived records, URLs, source hashes and compressed graph pages. No downloaded notebooks, competition data or full forum posts are bundled. `python -m rigorml notebooks --verify` checks file and page hashes, index agreement, edge endpoints and duplicate edges. `--stats` reports the inventory.

### Rebuild with public inputs

Use a fresh local directory `$META` containing the uncompressed v2428 files `UserAchievements.csv`, `Users.csv`, `Kernels.csv`, `Competitions.csv` and `KernelVersionCompetitionSources.csv`. Compare source SHA256 values with the [ledger](notebooks-c84.json). The [archive tarball](https://codeload.github.com/sajedjalil/Data-Science-Pipeline-Detector/tar.gz/d45eb220eb6a28da69b4781fbc18945e2cb47e21) used here had digest `d5bb4c22a2dc7e980fc092dbd68d9db8e716197b0427cb6ad633b7576dd3402b`. Keep it at `$META/survey.tar.gz`. The third command makes public network requests. Stop on rate limits and resume the same command after cooldown. A changed or removed source can block exact reproduction.

```bash
python -m benchmarks.campaign.notebook_archive "$META/survey.tar.gz" "$META/full.jsonl.gz" --workers 4
python -m benchmarks.campaign.notebook_snapshot "$META" --selection benchmarks/campaign/notebooks-c84-selection.jsonl.gz
python -m benchmarks.campaign.notebook_snapshot "$META" --selection benchmarks/campaign/notebooks-c84-selection.jsonl.gz --download
python -m benchmarks.campaign.notebook_build "$META" --out "$META"
python -m benchmarks.campaign.notebook_pack "$META" "$META/rebuilt"
for file in benchmarks/campaign/notebooks-c84*; do
  cmp "$file" "$META/rebuilt/$(basename "$file")" || exit 1
done
```

Compare all four files by name and digest. For a separate verification of reports, supply the matching `ForumMessages.csv` from the [pinned forum mirror](https://huggingface.co/datasets/Yarina/Meta_Kaggle_Dataset_Archive_2026-03-12/tree/315266ea0d3fb31ce3ca576b394af442a766f99d/metakaggle) and run `python -m benchmarks.campaign.notebook_build "$META" --openers`. Keep the resulting source cache outside version control.
