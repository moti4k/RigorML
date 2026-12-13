# Research a task before expanding the search

[Run a protected comparison](../system/CHALLENGE.md) · [Code atlas](NOTEBOOKS.md) · [Ranked solutions](SOLUTIONS.md) · [Transfer library](transfer-c110.tsv) · [Short-horizon example](../system/MICROSTUDY.md)

The first question is what was knowable at the time of a prediction. A repeated customer, an image tile and an order-book update each require a different unit of evaluation. Start with that unit and the actual metric. Keep the agent's independent solution available before reading external recipes.

```bash
python -m superml study "Forecast demand for new stores" --html demand.html > demand.json
python -m superml study "Вероятность оттока" --csv development.csv --target cancelled \
  --group customer_id --metric log_loss --html churn.html > churn.json
python -m superml study "HFT queue imbalance" --have quotes --have clock --html book.html
python -m superml study "Polymarket probability" --have rules --have event_id
python -m superml study "Solana inclusion delay and imitation of actions"
python -m superml study "Segmentation across different scanners" --have images --have masks
python -m superml study --contrasts --contest optiver-trading-at-the-close
python -m superml study --calls "groupby shift"
python -m superml study --review-sites --contest godaddy-microbusiness-density-forecasting
python -m superml study --stats
```

The offline lookup needs Python 3.12. Install [the core dependencies](../../ml_system/requirements.txt) for CSV diagnostics. Use only development rows. The HTML has no remote dependencies. Treat it as a local artifact because the brief, feature names and summaries may be sensitive. Repeating `--have` declares possible inputs. Each mechanism lists missing requirements. The system cannot verify a timestamp or an opportunity set from a declaration. English and Russian keywords route to a starting set. Refine the query or pass `--contest SLUG` to focus the team comparison.

## What happens inside

```mermaid
flowchart TD
    T[Task and available inputs] --> D[Development observations]
    D --> S[Shape, drift and label checks]
    D --> B[Original model and out-of-fold errors]
    S --> A[One falsifiable explanation]
    B --> A
    R[Primary paper or repository] --> H[Transfer conditions]
    K[Team accounts and code sites] --> H
    F[Local failures] --> H
    A --> P[Independent idea and negative control]
    H --> Q[Alternative mechanism]
    P --> V[Matched development evaluation]
    Q --> V
    V --> L[One finalist or original]
    L --> C[Confirmation then sealed audit]
```

`study` produces a research report with evidence links and proposed checks. `challenge research RUN` also includes the existing model's out-of-fold error concentrations, folds and feature support. Run `challenge add` with a trusted script or registered method for each chosen comparison. For other tasks keep the evaluator native. Neither command needs a second agent, a paid model endpoint or execution of downloaded notebooks.

### Translate observations into tests

| Observation | Mathematical question | First falsifier |
| --- | --- | --- |
| Many measurements move together | How concentrated are the singular values of standardized inputs? | Keep raw inputs alongside the projection. Check low-variance directions and source holdout. |
| Weak Pearson correlation | Can dependence be nonlinear? | Compare distance correlation with a block-preserving null. Test a spline against a linear term on new units. |
| Different populations | Does the input distribution change, or do conditional errors change too? | Compare adjacent historical windows and measure the same model on the later window. |
| Good ranking and poor probability estimates | Where do reliability and resolution fail? | Compare calibrated and raw probabilities on separately resolved events. |
| A signal looks good on completed actions | Which opportunities never produced an observed action? | Demand the full opportunity set, inactivity, decision clocks and a state-matched placebo. |

The initial diagnostic takes up to 48 numeric columns in input order and a deterministic sample of up to 2,048 development rows. It median-imputes for diagnosis only. With standardized matrix `X = U diag(s) Vᵀ`, report the rank, leading variance share and `exp(−Σ p log p)` with `p = s² / Σ s²`. This is the effective number of variance components. Fit any actual preprocessing on each training fold.

On at most 24 numeric inputs and 256 sampled rows, double-center pairwise distance matrices and take the square root of their normalized inner product. The screen also checks signed correlations in up to four development chunks, repeated feature signatures and low-cardinality states absent from earlier chunks. Binary signs depend on class coding. Unordered multiclass targets skip this association screen. With a time key, chunks follow time. Otherwise whole groups or rows are shuffled. The thresholds are exploratory heuristics. Neither the sampled statistic nor a method citation establishes significance, causality or a useful feature. Assess multiple searches and dependence before making claims.

Read the [NIST EDA handbook](https://www.itl.nist.gov/div898/handbook/eda/section1/eda11.htm), [PCA review](https://pmc.ncbi.nlm.nih.gov/articles/PMC4792409/), [distance correlation paper](https://arxiv.org/abs/0803.4101), [kernel two-sample tests](https://jmlr.org/papers/v13/gretton12a.html) and [label shift assumptions](https://proceedings.mlr.press/v80/lipton18a.html). These are separate tools. The built-in screen does not fit a drift correction or run a permutation significance test.

## Coverage and audit trail

| Evidence | Coverage on 13 December 2026 | Interpretation |
| --- | ---: | --- |
| Expanded code index | 85,295 distinct normalized programs with 722 contest tags | 39,614 contain explicit traced edges. Some programs have multiple tags. |
| Top-250 author lists | 2,919 linked programs, 1,039 with graphs | 390 distinct matched authors across the two lists. 388 have direct author links. The rest rely on archival handle matching. |
| Author ranks represented | 195 / 250 competitions and 216 / 250 notebooks | Overlapping people. These ranks belong to authors, not individual programs. |
| Full program graphs | 343,205 dependency edges | 5,583 distinct three-site signatures in 16,795 programs. Two neighboring edges share the same call site. |
| Direct-source rescan | 988 programs, 5,177 receiver chains in 645 programs | 528 distinct syntactic patterns. These overlap the graph corpus. |
| Primary Kaggle posts | 2,478 top-ten accounts across 538 contests | 416 contests have posts at distinct ranks. 334 yield at least one usable contrast. |
| Additional mechanism cards | 36 with 22 paper links, five repositories, six documentation links, two guides and one incident report | Proposed controls and rejection criteria. Other catalogs overlap. |
| Reported comparisons | 63 reviewed contrasts with 91 panel outcomes | The direction belongs to the author's stated comparison. |

The C84 base remains reproducible. The [supplement ledger](notebooks-c110.json) covers two waves of 500 **selected** versions. In all, 661 requests produced 570 source downloads, 82 size skips, eight connection errors and one rate-limit response. Collection stopped with 339 versions pending. Of the 570 downloads, 388 programs were new across 309 competitions, 161 were duplicates, 13 used another language and eight had no parsed Python. The compressed records contain structural facts and source anchors. No new notebook was trained or executed during collection.

`study --contrasts` compares top-ten posts within each contest. It skips duplicate ranks, caution-marked mentions and pairs without a difference. It prioritizes shared mentions, then differences on both sides. Check each cited post before treating a method as used. A ranking does not isolate a training effect. `--exclude SLUG` removes related contest sources including aliases joined by identical normalized programs. During strict blind evaluation postpone lookup entirely until the protocol allows it.

### Reading a code path

- In [GoDaddy version 115125741](https://www.kaggle.com/kernels/scriptcontent/115125741/download) cell 10 shifts forward to construct the target. In cell 5 the backward fill after a grouped lag deserves a different test. Perturb later values and neighboring counties and compare earlier predictors.
- [Optiver version 154475693](https://www.kaggle.com/kernels/scriptcontent/154475693/download) has grouped momentum and a direct difference in cell 14. Check input ordering and session resets at the actual call site. Versions [253402793](https://www.kaggle.com/kernels/scriptcontent/253402793/download) and [153211630](https://www.kaggle.com/kernels/scriptcontent/153211630/download) illustrate why related feature families should not be counted as independent replications.
- For [Jane Street version 216310265](https://www.kaggle.com/kernels/scriptcontent/216310265/download) check the metric denominator and fill behavior separately. In [DRW version 246871835](https://www.kaggle.com/kernels/scriptcontent/246871835/download) trace sample weights across learner-specific fit paths.

The [location ledger](review-c110.tsv) holds eight observations, each with a proposed test. The [chain scanner](chain_scan.py) records only direct receiver calls through optional column selection. Positions are cell, method end-line and end-column. It flags 129 centered windows, 85 backward fills and 27 negative periods across the direct sample. It cannot resolve dynamic dispatch, code execution order, feature eligibility or whether a branch ran. Never execute public code as part of indexing.

### Rebuild

```bash
python -m superml notebooks --verify
python -m superml notebooks --patterns --length 3 --limit 5
python -m superml atlas --language ru --out atlas.html
python -m superml study --contrasts > comparisons.json
```

To regenerate the structural records from private caches, run `python -m benchmarks.campaign.extend_notebooks NEW_CACHE --out benchmarks/campaign/notebooks-c110.jsonl.gz` followed by `python -m benchmarks.campaign.chain_scan BASE_CACHE NEW_CACHE`. Reproducing the exact manifest needs the saved status log and source hashes. A new public access attempt can return different availability. No service request is required for end users.

External social posts can suggest negative controls. Check the original publication time, revisions and an independent trace. Keep private-channel content and identity data out of public artifacts. For short-horizon and on-chain work see [microstructure diagnostics](../system/MICROSTUDY.md).
