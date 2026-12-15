# Does the entry skill get in the way?

We gave three fresh Codex subagent sessions the same three offline prediction tasks. One received the raw tasks. The others got [the preceding entry skill](https://github.com/moti4k/RigorML/blob/b0aff7c8b1e82206918c2c8bd4b08bf81f433e3e/skills/using-rigorml/SKILL.md) or [a shorter entry skill](pilot-entry.txt). The shorter pilot entry point used 2,124 bytes compared with 12,829 previously. The [current version](../../../../skills/using-rigorml/SKILL.md) restores the startup heading and a direct link to the preflight check (2,214 bytes). Supporting tools remain available on demand.

**Each session led on a different task.** Reducing instructions did not establish superiority or non-inferiority. On a new problem the researcher should be able to keep an independently written solution, challenge it and choose a different estimator. The evidence here does not justify forcing an ensemble or retuning all classifiers.

| Held task | Independent units | Plain session | Previous skill | Shorter skill |
| --- | ---: | ---: | ---: | ---: |
| A · [Wine](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) · log loss | 59 rows | **0.007039** | 0.014129 | 0.012708 |
| B · [Diabetes](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) · RMSE | 146 rows | 55.545697 | 56.396383 | **55.479391** |
| C · simulated common sensor drift · RMSE | 19 later batches of 30 | 0.362593 | **0.362409** | 0.362593 |

All scores are lower-is-better. The first and third sessions tied on C within the registered absolute tolerance of 1e-8. Only the two public **teaching** datasets and the generated sensor example were used. This is a local pilot, outside any official leaderboard.

## What changed in the code?

- On A all three got the argmax right on every row. The [plain fit](ridge/solve.py) used a regularized quadratic discriminant with temperature scaling. The [previous skill](stream/solve.py) blended heavy-tailed discriminants and linear probabilities. The [shorter skill](grove/solve.py) combined two regularized quadratic fits with different feature transforms. One observation accounted for 84.48% of the latter's total loss. Omitting that one row flipped the order against the plain fit. Keep the row in the score.
- On B shrinkage, nonlinear features and bounded regression differed across sessions. The shorter entry produced a blend. Its edge over the plain fit was about 0.066 RMSE. The paired interval includes zero.
- On C all three recovered the squared difference that cancels a common offset and a second product feature. The previous skill also tested rounded coefficients. Time was used for validation only. The tiny differences do not establish that one strategy is more reliable.
- The [paired analysis](paired.json) uses 2,000 resamples of rows on A and B, or whole batches on C. Every non-tied shorter-skill contrast includes zero in its nominal 95% interval. These intervals condition on the submitted predictors, assume exchangeable units, and omit between-session variance. C is a shifted synthetic example. These are exploratory diagnostics.

## Protocol and limits

The [brief](brief.txt) and [protocol](protocol.txt) set the same caps of 12 shell calls, 30 fits per task, 60 CPU seconds total and one numerical thread. The three roles reported 7, 8 and 8 calls and fit counts of 30/30/11, 28/29/25 and 27/28/19 respectively. Self-reported resource use was not independently metered. There was no fixed token budget. The sessions inherited the same default model setting and no prior conversation. We did not independently verify the backend revision. Each session worked in its own directory. Data access relied on instructions and directory separation, without an OS sandbox for this pilot. Both skill sessions had local supplementary material available. These conditions do not isolate prompt length alone.

Identical training and query CSV files were distributed with the target column omitted for query rows. The agents were asked to avoid external data, task identification, network access, other directories and delegation. Every predictor and prediction was [hashed](frozen.txt) before scoring. The coordinator generated the data and retained the labels. Two familiar datasets can have prior exposure. There was one session per condition, three tasks in one context per condition and no measurement of the effect of a multi-agent team.

## Reproduce the fitted predictors

```bash
python -m benchmarks.system.auto.forward.replay
```

The replay uses a temporary folder, reconstructs the six CSVs and withheld targets, checks scripts against the frozen manifest, refits and recomputes [scores](scores.json). Mac replay reproduced all nine CSV files byte for byte. Linux reproduced all scores within 1e-6 while the CSV bytes differed. One trailing space in the archived older recipe is reconstructed only for source verification. Note hashes document the initial freeze. Private run notes are omitted. A replay tests the code, not the process of generating a fresh idea.

A larger test should randomize many fresh families and sessions, limit and measure tokens as well as time, isolate projects at OS level and compare a single solver against a coordinated team. Retain all failures and compare native solutions before reading existing write-ups.
