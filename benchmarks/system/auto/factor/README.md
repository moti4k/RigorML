# A strategy that picked the first three columns

In a replay of four September panels, one rank signal was constant across assets for **all 2,724 decisions**. Reversing the input order replaced every selected asset. At a modeled cost of 5 basis points per unit traded, its mean hourly result moved from **+0.961** to **+1.364** basis points. Equal allocation returned **+1.323**. Column order alone reversed the comparison.

[Design before scoring](PROTOCOL.md) · [File pins](files.json) · [Scores](summary.json) · [Follow-up reversal](order.json) · [Source comparisons](SOURCES.md)

## Audit your own ranking

The offline command accepts a long CSV, one row per item per decision. Each decision must contain more than k distinct items. Preserve the actual input order. Higher finite scores rank first.

```csv
decision,item,score
09,A,0.8
09,B,0.5
09,C,0.5
10,A,0.1
10,B,0.4
10,C,0.8
```

```bash
python -m rigorml trading rank-audit scores.csv --k 2
```

At 09 the last slot is a tie. A stable sort takes B, and reversing the input takes C. At 10 both runs select C and B. The check reports **one changed slot out of four**. With m items tied across the boundary and r places left, reversing the input replaces min(r, m − r) selections. Ties entirely above or below the boundary do not count.

The audit checks exact ties in binary64, even for nonfinancial rankings. It cannot detect rounded near-ties or leakage in the scores. For a meaningful tie policy test a seeded draw, equal weighting of the tied group, or abstention. Choose before seeing outcomes.

## What failed in the experiment?

We independently implemented two signals from [101 Formulaic Alphas](https://arxiv.org/abs/1601.00991) on [Binance public spot bars](https://github.com/binance/binance-public-data). Formula 2 correlates ranked changes in log volume with ranked within-hour returns. Formula 3 correlates ranked opens with ranked base volumes. Both use a negative rolling correlation.

[One implementation](https://github.com/yli188/WorldQuant_alpha101_code/blob/3bb9918dd7b62039f41a585a9e37bfd67ce3719f/101Alpha_code_1.py#L125-L132) uses the pandas default rank axis. [Another](https://github.com/lansetaowa/alpha101-crypto/blob/bd7ae3551d1066dc55c7675d638c678699afe4e5/alpha_utils.py#L5-L14) ranks across columns. A default axis can be correct for other layouts. Our rows are hours. Ranking over all rows would allow future information into every percentile. Perturbing only the second half of a month changed all 3,240 tested earlier cells per formula and month in that invalid control. Neither causal alternative changed any tested prefix. We excluded the invalid variant from all performance scores.

Even with the right axis, absolute prices of these ten assets never changed rank within any month. Each rolling window for formula 3 therefore had a constant input. We mapped undefined correlations to zero as specified in advance. The resulting top three were BTC, ETH and BNB in the original panel order. Reversing the order selected TRX, DOT and DOGE. This diagnostic followed the original evaluation. We retain both results and reject the apparent edge.

## Modeled outcomes

| Formula and rank scope | Rank IC | Gross | Net at 5 | Net at 15 | Excess at 5 vs equal | Exact cutoff ties |
|---|---:|---:|---:|---:|---:|---:|
| 2 · same hour | 0.00242 | 1.061 | −2.083 | −8.371 | −3.405 | 1 |
| 2 · trailing 24 hours | 0.00529 | 1.178 | −2.008 | −8.380 | −3.331 | 0 |
| 3 · same hour | 0 | 0.981 | 0.961 | 0.920 | −0.362 | 2,724 |
| 3 · trailing 24 hours | 0.00223 | 1.401 | −1.190 | −6.373 | −2.513 | 0 |

All return columns are arithmetic mean basis points per holding hour. Rank IC is the mean within-hour Spearman correlation with the subsequent open-to-open return. We observed each bar through t, entered at the open of t+2 and measured through the open of t+3. We charged traded notional on both sides, including weight drift, initial entry and final liquidation. Cash earned zero. Each September from 2023 to 2026 contributed 681 decisions. No variant had even one month with both positive IC and positive net excess at 5 bps.

**Evidence ceiling E2.** This is a retrospective, fixed-survivor universe. Bar opens are hypothetical execution prices. Uniform costs are scenarios. There are no verified fills, spread, impact, borrow or intrabar latency measurements. The four months are discontinuous and share assets. No annualization, live claims or inference about the original authors' returns follows.

## Reproduce

From the repository root with NumPy and pandas available, run in a fresh directory. Only the fetch command needs the network for market data. It downloads 40 archives with their published checksums. The study also verifies the pinned SHA-256 values and the full hourly grid including the timestamp-unit change in 2025.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cd "$(mktemp -d)"
python -m benchmarks.system.auto.factor.fetch
python -m benchmarks.system.auto.factor.study
python -m benchmarks.system.auto.factor.order
```

The study writes summary.json and the follow-up writes order.json. Raw market data and third-party code stay outside the repository.
