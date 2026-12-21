# Does an additive bend help?

Register the same 20 development tables, transformations, whole units and outer partitions as in the [shortlist study](../shortlist/README.md). Their earlier outcomes have been seen. The motivation is [numerical embeddings](https://papers.nips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html). This test isolates a simpler additive basis with a fixed linear learner. The paper studied different architectures.

Fit on the first three partitions and score the fourth. Refit preprocessing within that fit. Preserve missingness indicators, standardized numeric features and one-hot categories. Keep the same ridge or logistic estimator as the archived linear control. Check its held loss against the archived value. Score pooled RMSE or binary log loss. Skip no task. Count a tie at relative tolerance 1e-8.

- **Primary** adds positive parts of standardized numeric values minus the fit quintile thresholds. Only vary columns with at least ten unique observed values, remove duplicate thresholds, skip extrema and leave the original numeric inputs intact. Apply the same thresholds to the evaluation data. Do not separately standardize the new columns.
- **Secondary** adds binary indicators above the same thresholds. This separates continuous hinges from steps.
- **Control for extra columns** adds as many zero columns as the hinge variant. Its predictions must agree with the base to numerical tolerance. No candidate is selected by the outer losses.

Record elapsed CPU separately for each model fit and prediction on the same features. Record the counts of eligible columns, added columns and the fraction of observed eligible held entries outside the observed fit range. Inspect differences by grouping, time order and metric. Count tasks once. Side analyses are descriptive. A fixed regularization penalty on a larger design changes effective shrinkage. Do not infer the best basis or a causal role for extrapolation from this comparison.
