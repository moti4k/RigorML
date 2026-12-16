# What to try independently

```mermaid
flowchart LR
    A[Observed values] --> B[Earlier complete origins]
    A --> C[Latest training origin]
    A --> D[Observed endpoint]
    B --> E[Learn mixture per group]
    C --> F[Compare simple forecasts and mixture]
    E --> F
    F --> G[Freeze a choice per group]
    G --> H[Refit chosen rule]
    D --> H
    H --> I[Sealed forecasts]
```

All M3 training inputs are positive, but the shortest histories have only 14 observations. Do not spend six parameters on a six-step trend. Estimate local slope by smoothing level innovations and a second slope from the whole history. If the two disagree, allow the extrapolation to fade. Fit on original scale and a stabilized log scale. Compare fixed smoothers with one that responds to the recent magnitude of surprises. For repeated phases, detrend with a symmetric running average inside the history. Shrink phase offsets when different cycles disagree. Leave raw repetition and the most recent level available.

For each declared group, reserve its last h observed values as pseudo-future. Learn nonnegative mixture weights on at most three earlier nonoverlapping blocks ending before that pseudo-future. Short inputs without these blocks contribute to judging but not estimating the mixture. Regularize toward a fixed diversified average. Choose the smallest average series error on the latest training block among the individual hypotheses, fixed average and learned blend. Refit weights including that block only after choosing. Keep series with no validation block in final scoring. No test-based switch. This assesses group decisions, with correlated series and no shared calendar guarantee. Original code is open to extra local predictors through the Python interface. The standard CLI runs no external code.
