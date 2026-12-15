# A fixed transfer test on bicycle rental demand

The [M5 implementation inventory](m5.json) led to a new question. Does a delayed group window help more when the system borrows the last observed deviation from normal demand? Shift before summarizing. In this application each index is a local calendar hour, with separate weekly reference values. The test adds a control-theory correction. This is a new combination in this study. No claim of scientific novelty.

Use [Fanaee-T, Bike Sharing, UCI](https://doi.org/10.24432/C5W894), CC BY 4.0, hourly 2011–2012. Predict demand for hour t before that hour starts. Assume that counts and weather through t−1 are available. No current-hour weather, component counts, future schedules or target-derived aggregates. Reindex the supplied local timestamps on a complete hourly grid. Missing outcomes stay missing. Keep prediction rows when supplementary inputs are missing.

Freeze two expanding origins, 1 January and 1 July 2012. Assess the two subsequent half-years separately. Strictly earlier available outcomes train an alpha 10 standardized ridge for each arm. The baseline uses hour crossed with weekday vs weekend, annual harmonics, linear trend and counts 1, 24 and 168 hours back. Add these mechanisms separately and in combination.

- A · Median demand at the same hour one to four weeks ago. Require three observations.
- B · Last hour's residual relative to its own four-week median.
- C · Transport B to this hour's scale by multiplying by the ratio of the two seasonal medians, offset by 10 rentals each and clipped to [0.25, 4]. Test A+B+C against A+B. Reject a general improvement unless both periods reduce RMSE with a positive lower bound.
- D · Observed lagged weather (temperature, humidity and wind), added to A+B. Compare against its availability mask and a 24-hour stale version. Check A+B+C+D to see whether C is redundant once weather is observed.

Use the same calendar and row mask throughout. Use 5,000 circular bootstrap replicates over 168-hour blocks, seed 2701. Adjust intervals across the two primary questions (C above A+B and D above A+B with availability) and both periods by Bonferroni. No adjustment of this recipe after seeing either period. Archived weather is an observation-time scenario. Original live publication times and revisions are unknown.
