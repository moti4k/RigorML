# How to compare market research implementations

A stronger test preserves the same observations, target, limits and scoring rule. A higher placement in a different contest cannot tell you what a particular change contributed.

Start with a problem. Choose one contrast below, define which side you predict will fail and test it on common inputs. Keep independent work separate from retrieval in blind evaluations.

```bash
python -m rigorml trading research "wunderfund" --paired
python -m rigorml trading research "rank" --paired --json
```

[15 comparisons in the library](../../../../skills/ml-trading/references/library.json) draw on **44 locations in 40 files from 26 repositories**. For notebook references the line numbers count the source of code cells joined by a single newline, in saved order. Links pin the full notebook. For other files they refer to the displayed file. Each observation carries a SHA-256 digest in the library.

## Limits of the evidence

- Public implementations can support a code-level comparison. A published leaderboard claim remains attributed to the author. A reference client or research library is not itself a trading strategy.
- The [hourly factor test](README.md) is a separate, reproducible retrospective diagnostic. Its evidence ceiling is E2. Negative or flat results matter. Nothing here verifies executed orders or audited returns.
- [Quote timing](../receipt/README.md) and [queue sensitivity](../passive/README.md) illustrate how a sign can change with the clock or fill assumption. They do not reproduce the bots linked below.
- For different contests or years, transfer only the proposed mechanism. Run a fresh comparison. A private implementation, missing fills or an unanswered timing question remains a gap.

## Find a contrast

[Jane Street](#jane-street) · [Optiver](#optiver) · [Ubiquant](#ubiquant) · [G-Research](#g-research) · [WunderFund](#wunderfund) · [IMC Prosperity](#imc-prosperity) · [Numerai](#numerai) · [WorldQuant](#worldquant) · [Two Sigma](#two-sigma) · [Rotman](#rotman) · [QuantConnect](#quantconnect) · [Quantopian archives](#quantopian-archives) · [Polymarket](#polymarket) · [Kalshi](#kalshi) · [DeFi hackathons](#defi-hackathons)

## Jane Street

Does learned memory beat decayed intraday history after a session reset?

- [evgeniavolkova/nn.py · file 196–211](https://github.com/evgeniavolkova/kagglejanestreet/blob/8598feb3ae28e470d1ed65661261f6f035a6e002/janestreet/models/nn.py#L196-L211) — The model constructs GRU or LSTM layers. State boundaries need to be checked in the caller.
- [scaomath/README.md · file 78–84](https://github.com/scaomath/kaggle-jane-street/blob/982828de70c538f32920aff3b2a7839ee6d67c23/README.md#L78-L84) — The write-up specifies a date gap. Recompute it from actual label availability for any new task.
- [scaomath/data_rolling.py · file 104–121](https://github.com/scaomath/kaggle-jane-street/blob/982828de70c538f32920aff3b2a7839ee6d67c23/data/data_rolling.py#L104-L121) — The running mean resets on date change. The missing-value fill reads the prior value before that reset.

Different Jane Street tasks. Reproduce the target and scoring rules of one task before comparing.

**Matched check** — Use identical lag availability, symbols and held days. Compare raw inputs, explicit daily moments and a gated state.

**Reconsider the idea if** carrying unavailable previous-session labels explains the gain.

## Optiver

Does quote duration add information to an auction snapshot?

- [Null-ice/14th-place-gold-cat-lgb-refit.ipynb · code cells 227–239](https://github.com/Null-ice/Kaggle-Gold-14th-Place-Optiver_Trading_at_the_Close/blob/63077892b5e1646b9228ad9fb22795e470fec1c3/14th-place-gold-cat-lgb-refit.ipynb) — Matched size and imbalance enter a ratio near the close. Audit zero matched sizes.
- [scottgrew/book_shape.py · file 161–173](https://github.com/scottgrew/optiver-volatility/blob/89df187ef947e5afee576dadfa319f03caba7cac/volatility/book_shape.py#L161-L173) — Spread is aggregated by elapsed time and over a late bucket.
- [Null-ice/README.md · file 7–9](https://github.com/Null-ice/Kaggle-Gold-14th-Place-Optiver_Trading_at_the_Close/blob/63077892b5e1646b9228ad9fb22795e470fec1c3/README.md#L7-L9) — The authors report 14th place for their ensemble. This does not isolate a feature.

These are separate closing-auction and realized-volatility tasks. Rank and target cannot transfer.

**Matched check** — On one prediction horizon use the same event cutoff and compare the latest spread, an event mean and a duration-weighted mean.

**Reconsider the idea if** an extra quote with the same price changes the time integral, or the feature uses the bucket end before it is known.

## Ubiquant

Compare contemporaneous peer ranks, deviations and own history.

- [pinouche/ubiquant_kaggle_competition.ipynb · code cells 19–42](https://github.com/pinouche/ubiquant-kaggle-competition/blob/2a275c7af0cda02d830c0facbac237d2ffa29568/ubiquant_kaggle_competition.ipynb) — The notebook transforms whole time groups and concatenates results.
- [IMOKURI/f100_vs_same_time.py · file 7–11](https://github.com/IMOKURI/ubiquant-market-prediction/blob/ea857492ed20618eefd08b075b97e97b91ab71af/src/features/f100_vs_same_time.py#L7-L11) — A feature subtracts the mean of the available array from the latest vector.
- [IMOKURI/f200_lag.py · file 6–16](https://github.com/IMOKURI/ubiquant-market-prediction/blob/ea857492ed20618eefd08b075b97e97b91ab71af/src/features/f200_lag.py#L6-L16) — The alternative uses changes within the available history.
- [pinouche/README.md · file 1–3](https://github.com/pinouche/ubiquant-kaggle-competition/blob/2a275c7af0cda02d830c0facbac237d2ffa29568/README.md#L1-L3) — Team reports 20th of 2,893. No independent reproduction of this placement.

The contest may supply a complete batch. A streaming deployment needs its own availability proof.

**Matched check** — Replay complete time groups and increasingly incomplete prefixes using the same scorer. Preserve original row keys.

**Reconsider the idea if** peer membership is unknown at prediction or concatenating sorted groups misaligns predictions.

## G-Research

Check that every feature, label and scaling statistic exists at the prediction clock.

- [qAp/README.md · file 2–11](https://github.com/qAp/gresearch_crypto_forecasting_kaggle/blob/1e92eb1906dfb340e3eefcfca3d7896e1414a33e/README.md#L2-L11) — A transformer-based solution has a separate preprocessing step. This is a description, not a held-out result.
- [qAp/preprocess.py · file 19–35](https://github.com/qAp/gresearch_crypto_forecasting_kaggle/blob/1e92eb1906dfb340e3eefcfca3d7896e1414a33e/spacetimeformer/data/crypto/preprocess.py#L19-L35) — The multi-asset pipeline defines a split before estimating feature statistics and repairs an infinite VWAP series.
- [SanchitAjmera/model.py · file 28–49](https://github.com/SanchitAjmera/G-Research-Crypto-Forecasting/blob/5999505027db4a26e7b8eb3fb4afcfdaf088f937/model.py#L28-L49) — The demo predicts Close using Target and scales before the time splits. This is invalid for predicting an undisclosed future residual.

The close-price demo uses a different target. Treat it as a failure probe for real-time transfer.

**Matched check** — Preserve time order, prepare statistics on the fitting interval only and perturb unavailable residual targets.

**Reconsider the idea if** changing later labels or quotes changes any earlier transformed vector or prediction.

## WunderFund

When does a learned gate repay its CPU cost over fixed time scales?

- [mnemonik-dev/train_ssm.py · file 75–89](https://github.com/mnemonik-dev/wunder/blob/006cfcb4c43ff282bf3518530d8076057d7fa58a/scripts/train_ssm.py#L75-L89) — State timescales are spaced on a log grid and the readout also sees raw inputs.
- [mnemonik-dev/README.md · file 134–146](https://github.com/mnemonik-dev/wunder/blob/006cfcb4c43ff282bf3518530d8076057d7fa58a/README.md#L134-L146) — The authors report local WP 0.6171 for a GRU and 0.6663 for its blend with a linear readout. The table does not test the state-space script or provide public scores.
- [londrwus/train_gru.py · file 37–51](https://github.com/londrwus/solution_wunderfund/blob/ec13ffb7f9d7ba38d6211b74923a8bbc9f7307e3/training/train_gru.py#L37-L51) — An input projection feeds a GRU with recurrent state.
- [londrwus/README.md · file 163–170](https://github.com/londrwus/solution_wunderfund/blob/ec13ffb7f9d7ba38d6211b74923a8bbc9f7307e3/README.md#L163-L170) — One author table reports 0.2958 for a blend and 0.2887 after a wider-model substitution. This is a lead about regression risk.

Check challenge edition, evaluator and input order. The reported ablation concerns a different task from Connectome.

**Matched check** — Reset per sequence and replay every warm-up row. Compare a diagonal state with an input projection plus GRU, using the same mask and deployment budget.

**Reconsider the idea if** the improvement depends on state leakage, a different row mask or an infeasible callback.

## IMC Prosperity

Can a portfolio hedge reduce joint tail risk within instrument limits?

- [jimmylim0823/round_5.py · file 133–146](https://github.com/jimmylim0823/IMC-Prosperity-2/blob/f211349c403cbab9f499872b84a8e874292a76de/round_5.py#L133-L146) — Order sizing considers outstanding buys and sells as well as current position.
- [JamesCole809/autotrader.py · file 696–733](https://github.com/JamesCole809/IMC-Prosperity-3/blob/ec791f149231d75da62804ace0639b257d1482c8/autotrader.py#L696-L733) — The hedge computes net delta across the underlying and vouchers.
- [JamesCole809/README.md · file 95–98](https://github.com/JamesCole809/IMC-Prosperity-3/blob/ec791f149231d75da62804ace0639b257d1482c8/README.md#L95-L98) — The team describes a failure to transfer a basket method to another basket.
- [jimmylim0823/README.md · file 19–21](https://github.com/jimmylim0823/IMC-Prosperity-2/blob/f211349c403cbab9f499872b84a8e874292a76de/README.md#L19-L21) — The authors report 189th overall. No algorithm-only ranking inferred.

Competition mechanics vary by round and year. Keep the two case rules separate.

**Matched check** — Compare per-product caps alone with caps plus net exposure accounting on identical simulated fills and expiry paths.

**Reconsider the idea if** one-sided fills breach limits or hedge turnover dominates the tail reduction.

## Numerai

Does a feature add information beyond known exposures?

- [numerai/example_model.ipynb · code cells 36–55](https://github.com/numerai/example-scripts/blob/f0e3f66a00af7f640c1458d311bc6b473164f18e/numerai/example_model.ipynb) — The tournament example trains a tree predictor. A commented expensive configuration is not measured evidence.
- [numerai/example_model.ipynb · code cells 158–173](https://github.com/numerai/example-scripts/blob/f0e3f66a00af7f640c1458d311bc6b473164f18e/signals/example_model.ipynb) — Signals evaluates neutral correlation and contribution to a benchmark by date.

Tournament and Signals use different contracts. These are reference implementations.

**Matched check** — Score raw predictions, neutral correlation and marginal contribution on the same mature eras. Keep neutralization inputs point in time.

**Reconsider the idea if** the apparent advantage disappears after exposure removal or depends on future benchmark predictions.

## WorldQuant

Check the axis and information set of a percentile rank before using it as a factor.

- [yli188/101Alpha_code_1.py · file 125–132](https://github.com/yli188/WorldQuant_alpha101_code/blob/3bb9918dd7b62039f41a585a9e37bfd67ce3719f/101Alpha_code_1.py#L125-L132) — The helper uses the default pandas rank axis. With dates in rows, it includes future dates if applied to the full panel.
- [yli188/101Alpha_code_1.py · file 290–298](https://github.com/yli188/WorldQuant_alpha101_code/blob/3bb9918dd7b62039f41a585a9e37bfd67ce3719f/101Alpha_code_1.py#L290-L298) — Formulas 2 and 3 correlate ranks over rolling windows.
- [lansetaowa/alpha_utils.py · file 5–14](https://github.com/lansetaowa/alpha101-crypto/blob/bd7ae3551d1066dc55c7675d638c678699afe4e5/alpha_utils.py#L5-L14) — The other helper explicitly ranks across tickers within a date.
- [lansetaowa/alpha_functions.py · file 11–24](https://github.com/lansetaowa/alpha101-crypto/blob/bd7ae3551d1066dc55c7675d638c678699afe4e5/alpha_functions.py#L11-L24) — The crypto translation applies this operation to price and volume signals.

Independent translations of the formula collection. Matrix orientation determines whether an axis is valid.

**Matched check** — Freeze time × instrument layout. Compare same-time ranks, trailing ranks and an intentionally invalid full-time control. Test a reversed column order.

**Reconsider the idea if** unreleased rows alter the prefix, or constant ranks leave only an arbitrary tie rule.

## Two Sigma

Separate entity shrinkage from model complexity.

- [fehiepsi/am-i-over-fitting.ipynb · code cells 45–59](https://github.com/fehiepsi/two-sigma-financial-modeling/blob/f8bc6ef748cfedc596c2c199da55b61abf9da072/develop/am-i-over-fitting.ipynb) — A clipped-training Ridge model blends predictions with per-ID means.
- [WayneDW/initial.py · file 29–44](https://github.com/WayneDW/two_sigma_financial_modeling/blob/2a00e063b965e3a534836cba81d6f1c9e1d21fda/code/initial.py#L29-L44) — The script counts nulls and fits shallow trees plus a linear component.
- [WayneDW/initial.py · file 58–61](https://github.com/WayneDW/two_sigma_financial_modeling/blob/2a00e063b965e3a534836cba81d6f1c9e1d21fda/code/initial.py#L58-L61) — The two clipped predictions are blended before applying the ID adjustment.

Observed notebook code alone cannot establish official private performance.

**Matched check** — Compare the same linear forecast with and without training-only entity means. Then add a tree with missingness features. Report unseen entities separately.

**Reconsider the idea if** a gain requires later target means or vanishes after entities turn over.

## Rotman

Does an apparent ETF deviation survive the cost of trading every leg?

- [m23jung/README.md · file 62–71](https://github.com/m23jung/ritc-2023-algo-trading/blob/855987689087162d5c86599d4fb59089af8e3595/README.md#L62-L71) — The team reports post-contest repairs to rejected orders, split remainders and currency conversion. Do not equate cleaned code with the submitted bot.
- [m23jung/strategy.py · file 240–265](https://github.com/m23jung/ritc-2023-algo-trading/blob/855987689087162d5c86599d4fb59089af8e3595/strategy.py#L240-L265) — The ETF strategy checks both constituent books and the conversion route.
- [rithums/Bollinger Band Trading Strategy.py · file 73–84](https://github.com/rithums/Rotman-Algorithmic-Trading-Competition-Strategies/blob/6eedce0a3ccdb9fe973cb61944912c5a034c0626/Bollinger%20Band%20Trading%20Strategy.py#L73-L84) — The separate script forms Bollinger bands from a window of prices. This alone does not measure parity.

One competition simulator and a separate educational trading script. No common scoreboard.

**Matched check** — Replay a bands-only diagnostic and fee-aware basket parity under the same depth, FX marks, position caps and failed-leg scenarios.

**Reconsider the idea if** the apparent spread disappears at executable size or exposure cannot be unwound before the round ends.

## QuantConnect

Stress expiry selection and price-unit sensitivity in example strategies.

- [QuantConnect/FuturesMomentumAlgorithm.py · file 41–60](https://github.com/QuantConnect/Lean/blob/8d37eb82315f2c806a82cf467a72e335c78bdda8/Algorithm.Python/FuturesMomentumAlgorithm.py#L41-L60) — The trend input uses SPY. Contracts beyond 90 days are sorted in descending expiry order before taking the first, despite a front-contract comment.
- [QuantConnect/PriceGapMeanReversionAlpha.py · file 119–139](https://github.com/QuantConnect/Lean/blob/8d37eb82315f2c806a82cf467a72e335c78bdda8/Algorithm.Python/Alphas/PriceGapMeanReversionAlpha.py#L119-L139) — The gap check compares a percentage move to a price-level standard deviation. Verify units before transfer.

Examples illustrate implementation risks. Test each instrument universe separately.

**Matched check** — Check selected symbols on a fixed chain, then rescale all price fields by ten and compare standardized signals.

**Reconsider the idea if** the actual expiry differs from the intended roll, or a pure unit change flips the signal.

## Quantopian archives

How much of a factor ranking survives realistic turnover?

- [quantopian/performance.py · file 56–68](https://github.com/quantopian/alphalens/blob/77084f1e4c2c0be407e032d444fb19e4be4b0f37/alphalens/performance.py#L56-L68) — The information coefficient is a Spearman correlation with forward returns grouped by date.
- [quantopian/txn.py · file 137–146](https://github.com/quantopian/pyfolio/blob/4b901f6d73aa02ceb6d04b7d83502e5c6f2e81aa/pyfolio/txn.py#L137-L146) — Slippage is subtracted using traded value. This approximation cannot recover queue fills.

A predictive diagnostic and an accounting routine serve different questions.

**Matched check** — Compare date-wise rank correlation with realized exposure-matched returns and a cost sweep on the same dates.

**Reconsider the idea if** returns rely on an untradeable timestamp, dropped delistings or ignoring the value traded.

## Polymarket

Distinguish a visible quote, the marginal price for a size and the volume-weighted fill price.

- [Polymarket/get_orderbook.py · file 12–18](https://github.com/Polymarket/py-clob-client/blob/b076b04d61135657e25dccc1bbd6866a96bd8c6e/examples/get_orderbook.py#L12-L18) — The example reads a snapshot and its hash. It has no evidence of a fill.
- [Polymarket/builder.py · file 217–235](https://github.com/Polymarket/py-clob-client/blob/b076b04d61135657e25dccc1bbd6866a96bd8c6e/py_clob_client/order_builder/builder.py#L217-L235) — Sell-side depth traversal returns a price level and handles insufficient fill-or-kill size. It does not report realized proceeds.

Historical client examples. Check current contracts and rules before interpreting any data.

**Matched check** — Rebuild depth for a fixed order size. Check receipt time, tick size, settlement, partial fills and explicit fees.

**Reconsider the idea if** the requested size is unavailable or profit depends on treating a marginal price as a guaranteed average.

## Kalshi

Can ticker snapshots and trade prints explain the same events?

- [Kalshi/clients.py · file 155–175](https://github.com/Kalshi/kalshi-starter-code-python/blob/08fd693c0ff0080179d97126536436f0498df036/clients.py#L155-L175) — The trade query allows a ticker, cursor, limits and timestamp bounds.
- [Kalshi/clients.py · file 200–216](https://github.com/Kalshi/kalshi-starter-code-python/blob/08fd693c0ff0080179d97126536436f0498df036/clients.py#L200-L216) — A WebSocket subscription requests ticker updates. This is a different observation process.

Both examples are from the same starter client. Neither establishes historical depth or fill priority.

**Matched check** — Match unique trades across cursor pages, log arrival times and compare last print with contemporaneous two-sided quotes under the event rules.

**Reconsider the idea if** duplicate pages change the result, trades are stale or the two sides have different resolution terms.

## DeFi hackathons

Compare an external volatility input with a size-dependent fee curve.

- [MarcusWentz/EthRealizedVolatility.sol · file 14–30](https://github.com/MarcusWentz/eth-new-york-2025/blob/2b225b569fe253e427d4a7db0f77a999f3e5f82b/src/EthRealizedVolatility.sol#L14-L30) — The example reads a volatility feed answer without returning its update time to this caller.
- [jpw993/VolBasedDynamicFee.sol · file 43–51](https://github.com/jpw993/ethlondon_dynamicfeehook/blob/e4d75517e2cc3e0e4f474a14d4132d31e8c745c7/Uniswap/src/VolBasedDynamicFee.sol#L43-L51) — The fee function combines scaled volume and squared volatility using integer arithmetic.
- [jpw993/VolBasedDynamicFee.sol · file 61–71](https://github.com/jpw993/ethlondon_dynamicfeehook/blob/e4d75517e2cc3e0e4f474a14d4132d31e8c745c7/Uniswap/src/VolBasedDynamicFee.sol#L61-L71) — The hook updates fees from current inputs before a swap.

ETHGlobal prototypes. Replaying a fixed swap path does not estimate how routing would change.

**Matched check** — Replay fixed fees and dynamic fees with identical inventory, delayed oracle updates, consistent token decimals and inclusion costs.

**Reconsider the idea if** the result needs a future oracle round, unchanged demand at higher fees, or perfect transaction ordering.

## Additional reading

- The [original formula paper](https://arxiv.org/abs/1601.00991) defines the alpha expressions. Different rank axes and input contracts can change their meaning.
- Read [the ETF arbitrage case](https://rotmanfrtl.github.io/RITCx-Algorithmic%20ETF%20Arb%20Case.pdf) for a simulator specification. Check the actual round before applying a cost or position limit.
- [Volatility Hook](https://ethglobal.com/showcase/volatility-hook-3xkyp) and [Dynamic AMM Fees](https://ethglobal.com/showcase/dynamic-amm-fees-x3x1v) document the hackathon designs. Check the deployed feed, units and demand response independently.

## Verify the cited spans

From the repository root, set PYTHONPATH to the checkout and use a temporary working directory. The opt-in fetch reads published files as data. It never imports or runs them. The second command rechecks the local cache offline. These checks cover file identity and span bounds. They cannot verify performance or the interpretation of a source.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cd "$(mktemp -d)"
python -m benchmarks.system.auto.factor.verify --fetch
python -m benchmarks.system.auto.factor.verify
```
