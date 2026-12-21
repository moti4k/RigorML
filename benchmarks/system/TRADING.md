# Can an agent find a trading edge?

[Skill](../../skills/ml-trading/SKILL.md) · [Research library](../../skills/ml-trading/references/library.json) · [Input formats](../../skills/ml-trading/references/formats.md) · [Preregistered comparisons](../../experiments/journal.md) · [Quote studies](TEMPORAL.md)

**Could a resting bid have matched?** [Replay a binary token](auto/passive_queue/README.md) with two clocks, competing queue assumptions, partial quantities and missing exit prices.

**Where did the forecast edge go?** [Reconcile binary positions and check selection across time blocks](auto/execution/README.md). In the worked example, completed pairs earn 0.16 while the full portfolio loses 0.77. Run the same offline checks on your own attempt log.

**Two-venue replay.** In [eight held BTC and ETH panels](auto/venues/README.md), peer data helped forecast activity five times and displayed queue clearance once at 250 ms. Only seven price signals crossed the threshold. [Check your own feeds](auto/venues/README.md#try-your-own-feeds) with the offline intensity command.

**December 16, 2026.** The [paired BTC forecast study](auto/binary/README.md) kept each market’s own forecast. The blend failed on both venues. The timing control shows how five extra minutes can distort a cross-market comparison.

**Decision on December 13, 2026. Keep the controls.** A prompt that asked for counterarguments changed exposure much more than forecast quality. Entry checks invalidated 34 apparent wins in a deliberately constructed accounting test. Six spot rules failed the joint screen. A follow-up timing rule lost its advantage on later dates. These are historical simulations with no order placement.

```bash
python -m rigorml trading plan "LLM crypto volatility" --have daily_closes
python -m rigorml trading research "astra" --limit 4
python -m rigorml trading research "queue latency" --kind code
python -m rigorml trading barriers skills/ml-trading/references/limits.json
python -m rigorml trading verify
```

Run from the root with Python 3.12. These commands need no API key, downloads or model calls. The planner matches keywords and declared inputs. A match leads to an audit, never automatic approval.

```mermaid
flowchart TD
    Question[What is the claimed improvement?] --> Forecast[Better probabilities]
    Question --> Orders[Better execution]
    Question --> Portfolio[Better allocation]
    Forecast --> F[Freeze events and blind prompts]
    F --> B[Score all rows against a mechanical rule]
    Orders --> E[Verify entry, maturity and fill evidence]
    E --> L[Bound uncertainty and reconcile both legs]
    Portfolio --> S[Match total exposure by date]
    S --> T[Test timing separately on new assets]
    B --> V[Check cost, delay, selection and fresh dates]
    L --> V
    T --> V
    V --> D[Retain control, repair evidence or lock a forward test]
```

## Would a different column order change the result?

[Run a ranking audit](auto/factor/README.md) on any top-k score table. In a retrospective experiment, one factor produced a constant signal for all 2,724 decisions. Reversing the assets changed an apparent loss against equal allocation into a win. [Compare 15 implementation choices](auto/factor/SOURCES.md) across competitions, research libraries and venues, including cases where a transfer fails.

```bash
python -m rigorml trading research "worldquant" --paired
python -m rigorml trading rank-audit scores.csv --k 3
```

## What we took from the public desk

We reviewed [51bodila's awesome-chatgpt-trading at 7e7beae](https://github.com/51bodila/awesome-chatgpt-trading/tree/7e7beaeffc283f8b3f93e5bc888138cc217ea233). Credit to [@51bodila](https://github.com/51bodila) for the original strategy guides and desk. [Their notice](https://github.com/51bodila/awesome-chatgpt-trading/blob/7e7beaeffc283f8b3f93e5bc888138cc217ea233/NOTICE.md) covers the written materials under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and code under MIT. This project links all 44 guides and the 13 corresponding programs. The test designs, counterexamples and Python implementations here are independent. We did not execute the third-party agents or import their trading interfaces.

| Mechanism | What the source does | How RigorML handles it |
| --- | --- | --- |
| Research, dissent and risk | [The desk](https://github.com/51bodila/awesome-chatgpt-trading/tree/7e7beaeffc283f8b3f93e5bc888138cc217ea233/desk) divides roles. [Rules](https://github.com/51bodila/awesome-chatgpt-trading/blob/7e7beaeffc283f8b3f93e5bc888138cc217ea233/desk/openai_tradingagents/laws.py#L124-L165) can shrink or veto a proposal. | Separate model judgment from a reproducible veto. Test additional review with the same inputs and action rule. Treat uncalibrated confidence as a forecast to score. |
| Model identity | The [Vibe adapter](https://github.com/51bodila/awesome-chatgpt-trading/blob/7e7beaeffc283f8b3f93e5bc888138cc217ea233/desk/openai_tradingagents/stages.py#L44-L55) can replace an Astra request with another configured model. [Another path](https://github.com/51bodila/awesome-chatgpt-trading/blob/7e7beaeffc283f8b3f93e5bc888138cc217ea233/desk/openai_tradingagents/llm.py#L1-L8) describes retrying a refused request. | Keep one explicit request model, abort on observed changes, record failures and distinguish the request from a separately attested serving snapshot. |
| Forecast accounting | [The resolver](https://github.com/51bodila/awesome-chatgpt-trading/blob/7e7beaeffc283f8b3f93e5bc888138cc217ea233/desk/openai_tradingagents/score.py#L19-L83) compares highs and lows to stop and target after the signal date. Entry is parsed but never used to check a fill. | For resting orders require an eligible entry, finite maturity and a range when the order of intraday events is unknown. A call intended as immediately filled would need an actual execution record. |
| Portfolio replay | [The shared backtest](https://github.com/51bodila/awesome-chatgpt-trading/blob/7e7beaeffc283f8b3f93e5bc888138cc217ea233/code/qtlib.py#L86-L107) delays target weights and approximates turnover by weight changes. | Retain a positive lag. Rebalance from positions after price drift, budget fees, liquidate at the end and initialize drawdown from cash. Reject missing daily observations. |
| Signal transfer | [The crypto example](https://github.com/51bodila/awesome-chatgpt-trading/blob/7e7beaeffc283f8b3f93e5bc888138cc217ea233/code/strategies/crypto_trend.py) combines a moving average and exponentially weighted volatility. | C93 splits these mechanisms and uses a fixed rolling sample volatility for easy inspection. It measures a variant, so conclusions apply to that variant alone. |

## C91 · Does asking Astra for a counterargument help?

[Ballots and derived returns](trading-c91.json) · [Full results](trading-c91-results.json) · [Blinding and execution](trading_panel.py) · [Scorer](../../ml_system/trading_panel.py)

The [December 11 X post as captured by a public mirror](https://teapawt.net/51bodila/status/2131510522814091535) points to the desk. We found no independently reconcilable trades for the claim in that post. The [OpenAI release](https://openai.com/index/introducing-gpt-6-3-astra/) and [Rogo evaluation](https://rogo.com/blog/GPT-6.3) cover finance workflows such as modeling and document analysis. We found no separately replicated Astra 6.3 trading advantage in the reviewed sources. Results for GPT-6 Astra in [Quant-Arena](https://lab.einsia.ai/quant-arena/) belong to a different model label.

We made **42 completed structured calls** requesting `gpt-6.3-astra` using Codex CLI 0.177.3, low reasoning effort. No local model fallback, observed tool action or transport retry occurred. The receipts capture the requested model, prompt digests, probabilities and usage. They cannot independently identify the backend checkpoint. The test measures a prompt instruction inside a single call, not the full desk or hidden reasoning. There were 513,992 reported input tokens, including client context and cached inputs, and 1,988 output tokens. Inference and infrastructure costs are excluded from simulated returns.

- Six surviving USDT spot markets on Binance, BTC, ETH, BNB, XRP, LTC and SOL. Each origin was isolated, starting June 1, 2026 and spaced ten days apart through November 18. The latest stressed exit was November 27. Origins follow the [published May 18 knowledge cutoff](https://developers.openai.com/api/docs/models/gpt-6.3-astra). Selection of survivors, recognizable histories and subsequent model changes still matter.
- Each anonymous row supplied 1-, 7- and 21-day returns, 21-day sample daily volatility, distance from a 22-close peak and recent relative volume. No ticker, date, exact price, news or outcome was included in the forecast packet. The prompt order within a date was shared between arms. The review asked for a directional thesis, a counterexample, shared market exposure and shrinking uncertain probabilities. These instructions changed together.
- The primary target was a strictly positive change between the closes of days +1 and +8. Outcomes were positive in 44/108 slots. Each selected long used one sixth of current cash and entered at probability ≥0.55. Unused slots stayed in cash. Both legs paid proportional charges. Matched exposure distributes an identical total allocation across all six names each round.

| Forecast or policy | Brier ↓ | Entries / 108 | Net at 10 bp per side | Matched exposure | Net at 25 bp | Delayed 1 day, 25 bp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant 0.5 | 0.250000 | 0 | 0% | 0% | 0% | 0% |
| 21-day direction, 0.55 or 0.45 | **0.240463** | 47 | +4.20% | +4.07% | +1.79% | +1.16% |
| Direct | 0.251397 | 17 | +2.80% | +1.50% | +1.92% | +1.92% |
| Review | 0.248211 | 4 | +1.20% | −0.42% | +0.99% | +2.33% |
| All slots, every round | — | 108 | −28.80% | −28.80% | −32.54% | −18.63% |

**Paired change in Brier was −0.003186**, with a descriptive 95% block interval of [−0.011807, +0.004079]. We resampled all assets jointly in three-date circular blocks, 4,000 times with seed 91. Each prompt won nine dates. Four selected entries provide little information about the profitability of review. The reversed-row repeat on six dates changed 2/36 threshold decisions and moved probabilities by 0.00783 on average. It also used a fresh generation, so order alone cannot explain the changes. A proper follow-up would cross fixed and reversed order with repeated calls and a matched compute budget on new observations.

## C92 · Does a target imply an entry?

[Cases and transitions](trading-c92-results.json) · [Test design](barrier_audit.py) · [Independent resolver](../../ml_system/trading_barriers.py)

These **synthetic limit instructions on historical prices** use all 108 C91 opportunities, independent of model forecasts. They do not reconstruct anyone's trades. Set a long limit 2% below the signal close, a stop 4% below entry and a target 4% above it, valid for seven whole UTC days starting on day +2. Keep the same horizon for both scoring conventions.

| Accounting step | Count |
| --- | ---: |
| Target before stop ignoring entry, stop first on a dual hit | 76 |
| Among those 76, orders with no fill | **34** |
| All filled orders | 74 |
| Multiple feasible paths | 13 |
| Of those, uncertain success versus only uncertain timing | 8 versus 5 |
| Target reached after entry before stop and expiry | **23 to 31** |

The per-call mean spans −0.172% to +0.311% at 10 bp per side. These are bounds under a touch-fill model without queue or impact. Overlapping instructions share no capital constraints here, so the mean is inappropriate for portfolio compounding.

Consider a buy limit of 100 with stop 90 and target 110. A bar opens at 104, reaches 115 and 98, then closes at 101. If the high came first the buy could still be open. If the low came first it could already have hit its target. When both barriers are reached, even two canonical sequences of OHLC points can miss a feasible intrabar reversal. The [fixture](../../skills/ml-trading/references/limits.json) walks through the simpler case.

## C93 · What is actually adding value?

[Full family and paired daily differences](trading-c93-results.json) · [Study](strategy_transfer.py) · [Rebalancing and comparisons](../../ml_system/trading_rules.py)

The six C91 assets supply 1,461 return days during 2022–25 with warm-up beginning in October 2021. Every arm starts from cash and liquidates on the last day. On return day i, the default decision is at close i−2 and the rebalance at close i−1. Cash earns zero. Given pretrade risky weights h, targets w and the proportional fee f, post-cost capital as a fraction of opening equity solves `q = 1 − f Σ |q w − h|`. Rebalancing from drifted holdings captures turnover even when targets stay constant.

| Long-only variant | Net compounded | Max drawdown | Matched net | Excess bp/day | Joint lower bp/day | Positive years | Stressed bp/day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Above 50-close mean | +64.63% | 40.03% | +75.14% | −0.44 | −8.81 | 1 | +0.15 |
| 40% volatility cap per sleeve | +108.11% | 44.24% | +118.83% | −0.53 | −8.90 | 1 | −0.63 |
| Both | +67.95% | 27.31% | +83.76% | −0.73 | −9.09 | 2 | −0.42 |
| Two best over 21 days | +98.62% | 67.35% | +57.47% | +2.29 | −6.08 | 2 | −2.10 |
| Two worst over seven days | −83.95% | 87.68% | +57.47% | −14.01 | −22.38 | 0 | −19.20 |
| Inverse volatility | +48.76% | 67.04% | +57.47% | −0.91 | −9.28 | 1 | −1.22 |

The matched portfolio spreads the same target risky fraction uniformly and pays its own costs. Excess is the average paired daily difference in simple net returns. The cap per name is `min(1, 0.40 / annualized volatility)` times one sixth. Annualization uses 365 days and the last 30 daily returns. Turnover explains part of the momentum result. Compounded return fell from +204.01% before charges to +98.62% at 10 bp per traded notional.

The screen required at least three positive years, a positive joint one-sided lower bound and positive excess after doubling lag to two days and raising costs to 25 bp. The bound subtracts the 95th percentile of the maximum centered mean across the six rules, using 2,000 shared 30-day circular block draws with seed 93. This is a fixed-family diagnostic under dependence. It does not cover prior informal research or regime selection. **No variant passed.**

## C94 · Follow the surprising control

[Result and paired log differences](trading-c94-results.json) · [New basket and windows](timing_transfer.py)

If uniform allocation at the cap's exposure beats per-asset sizing, perhaps **when** to reduce risk matters more than **which** coin to reduce. We froze the new rule before replay. Each day average the six capped exposure fractions and distribute that amount equally. Compare to a fixed two-thirds risky allocation, chosen near C93’s 65.68% average. ADA, DOGE, LINK, DOT, BCH and TRX form a second survivor basket. The assets share market conditions with C93. Each window starts in cash.

| Period | Timing vs fixed, net | Drawdown, timing vs fixed | Excess log growth bp/day | Lower bound | Stressed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2022–25 | +58.64% vs +15.61% | 37.90% vs 51.93% | +2.17 | −0.26 | +2.55 |
| Jan–Nov 2026 | −32.67% vs −29.35% | 41.92% vs 38.39% | −1.44 | −5.52 | −1.57 |

Each period required a positive one-sided lower bound, no larger drawdown and positive excess after cost and delay stress. Both failed. The saved retrospective constant-exposure comparison uses the evaluation-period mean and is strictly diagnostic. The later reversal argues for a new forward sample before another parameter search.

## From the book to an outcome

Use [paired forecast diagnostics](auto/forecast_value/README.md) to compare the original target with predictions of the move remaining after a declared delay. For simultaneous changes of side, test the swap against the original forecast. Quote direction, settlement and the price of crossing twice are different targets. Keep the receipt times of both legs, the observed opportunity count, attempted requests and actual fills separate.

## How to triage the evidence

The [160-card library](../../skills/ml-trading/references/library.json) has 44 strategy examples, 31 code reviews, 45 preprints, nine other research sources, 18 documentation entries, four reports, five unverified accounts and four local studies. A single repository can contribute several cards. The categories describe provenance. They do not measure replication or count independent positive results. The notes draw on public abstracts, methods, documentation and specific code locations. We have not reproduced every cited paper or run every platform.

| Question | Evidence and design consequence |
| --- | --- |
| Should the model gather facts, debate, or forecast? | [TradingAgents](https://arxiv.org/abs/2412.20138) separates roles. [Reasoning-cost experiments](https://arxiv.org/abs/2609.30705) raise concerns about repeated generations and changing decisions. First measure how often a more expensive review changes the action, then whether those changes help on held dates. |
| Is the model seeing the future? | [FinCAD](https://arxiv.org/abs/2605.24564) studies knowledge in model parameters. An [event study](https://arxiv.org/abs/2611.22177) motivates a ticker-only placebo. [LiveTradeBench](https://arxiv.org/abs/2511.03628) motivates prospective streams. Use a clock for releases and another for receipt. Retain the identity-only and no-news controls. |
| Did the model select an asset or ride the market? | A [factor attribution preprint](https://arxiv.org/abs/2611.19530) reports large exposure contributions. A [daily Nasdaq study](https://arxiv.org/abs/2612.04972) motivates comparing to a lag-only forecast. C91 uses a cheap directional rule while C93 and C94 isolate the allocation mechanism. A matched dollar allocation still leaves beta and style risk. |
| Does more research help near expiry? | [TimeSeek](https://arxiv.org/abs/2604.04220) varies time to close and retrieval. [Prediction Arena](https://arxiv.org/abs/2604.07355) distinguishes forecasting and realized trades. Stratify by event age and price uncertainty. Compare probabilities on every opportunity before selecting trades. |
| Is an apparent HFT edge executable? | [Order flow imbalance](https://arxiv.org/abs/1011.6402) can explain a simultaneous move. [DeepLOB](https://arxiv.org/abs/1808.03668) motivates learning temporal book features. Check the first **future** tradable markout after processing, queue advancement and fees. Use [conservative queue modeling](https://github.com/nkaz001/hftbacktest/blob/5f3ec40b2afb764e0fea112f941ed85523ef4e88/hftbacktest/src/backtest/models/queue.rs) and [separate slippage assumptions](https://github.com/nautechsystems/nautilus_trader/blob/62e77a343d9bba929876cc2468bd96802113779a/crates/execution/src/models/fill.rs). |
| Can paper results transfer across venues? | [Paper-account limitations](https://docs.alpaca.markets/docs/paper-trading), [Qlib](https://github.com/microsoft/qlib/blob/8a165037314818e6d6b93dc165841e5582063a74/qlib/backtest/exchange.py), [FinRL](https://github.com/AI4Finance-Foundation/FinRL/blob/18ac1ee242aaf69f6a3617e278208d990f47d6b7/finrl/meta/env_stock_trading/env_stocktrading.py) and [Vibe-Trading](https://github.com/HKUDS/Vibe-Trading/blob/0acef795cc3aa51c3248ead04e9de6ea74f20755/agent/backtest/perpetual_risk.py) motivate separate availability, cash, financing and margin tests. Reject a result that requires impossible fills even when forecast accuracy improves. |
| Can a contract be bought at the displayed value? | [PolyBench](https://github.com/NostalgiaJohn/PolyBench/blob/280fbb3b29d925f1167005ee03b6116f78761504/evaluation/evaluate_mimo.py) walks ask levels for size. [PrediBench](https://github.com/PresageLabs/PrediBench/blob/7599973b807463b67f17bf2ffa3d44b0872e9229/predibench-core/src/predibench/backend/pnl.py) interpolates daily marks in reporting. Never use an interpolated mark for a decision. Model opposing bids on [Kalshi](https://docs.kalshi.com/getting_started/orderbook_responses), [Polymarket fees](https://docs.polymarket.com/trading/fees) and [resolution](https://docs.polymarket.com/concepts/resolution) before claiming a spread. |
| What changes on a token launch? | [Launch-factory analysis](https://arxiv.org/abs/2609.10246), [Solana rug-pull detection](https://arxiv.org/abs/2603.24625) and [survivorship research](https://www.sebastianstoeckl.com/publications/wp2022_liebi_survivorship/) motivate grouping by creator, keeping abandoned tokens and separating early risk from an impossible exit. Do not extrapolate our liquid-coin results. |
| What belongs in the search budget? | [Deflated Sharpe](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf) and [dependent multiple testing](https://www.ssc.wisc.edu/~bhansen/718/RomanoWolf2005.pdf) motivate recording every tested variant and dependence. C93 implements a centered max-mean block diagnostic. It does not implement either paper's full estimator. |
| What should a social claim change? | The [X mirror](https://teapawt.net/51bodila/status/2131510522814091535), [GitHub discussion](https://github.com/HKUDS/Vibe-Trading/discussions/275) and [Reddit postmortem](https://www.reddit.com/r/algotrading/comments/1tyc4nb/i_ran_an_evolutionary_system_live_for_60_days/) suggest testing fallback, null perturbations and the live handoff. No claimed return from these accounts is used in the results. |

**Next discriminating test.** On a fresh point-in-time event stream, ask the model to extract a signed change, its units, publication time and exact supporting passage. Freeze the same forecast model with and without the extracted information, add a deterministic parser and a ticker-only placebo, and evaluate after the actual response delay. Score extraction errors before market outcomes. Start with a small held document sample and stop when the facts cannot be reconstructed. This isolates an identifiable information contribution from generic pattern recognition on prices.

## Reproduce the evidence

[Binance public spot archives](https://github.com/binance/binance-public-data) provide the data. The [reader](spot_archive.py) checked 720 monthly zip files and their publisher SHA256 files, the time unit change in 2025, UTC boundaries, expected calendar lengths and valid prices. Archive hashes are recorded. No market data subscription, broker or order API is involved.

```bash
# Offline. Checks receipt hashes, model scores, call transitions and block statistics.
python -m rigorml trading verify
python -m unittest benchmarks.system.tests.test_trading

# Online archive retrieval. Run from the repository root in an empty scratch area.
work=$(mktemp -d)
python -m benchmarks.system.trading_panel download "$work/panel"
python -m benchmarks.system.trading_panel audit "$work/panel"
python -m benchmarks.system.barrier_audit "$work/panel" --check
python -m benchmarks.system.strategy_transfer "$work/long" --download --check
python -m benchmarks.system.timing_transfer "$work/timing" --download --check

# Optional independent cash / shares check with the pinned NumPy and pandas packages
python -m benchmarks.system.trading_crosscheck "$work"
```

The [independent checker](trading_crosscheck.py) reads the original close column again, derives weights with rolling data frame operations and uses cash, quantities and bisection. The main engine uses drifted weights and a fixed point. On the recorded inputs all four Brier scores agreed within 1e−12. The largest absolute difference across 60 return and drawdown checks was 1.21e−13 or less. This cross-check verifies accounting, not assumptions about future execution.

For an **optional new sampling experiment** with an authorized Codex account, use `python -m benchmarks.system.trading_panel ballot "$work/panel"` followed by `python -m benchmarks.system.trading_panel score "$work/panel"`. This explicitly uses a model quota, writes only in the scratch directory and resumes recorded calls. The prompt and model name alone do not guarantee identical outputs. Keep the original receipt intact.

The daily studies omit market impact, venue-specific fee tiers, outages, taxes, financing and real order queues. Selecting assets that survived the full interval limits generalization. Historical candles cannot prove tradability at size. For existing high-frequency quote and event cash-flow checks see [temporal research](TEMPORAL.md) and [venue requirements](../../skills/ml-trading/references/markets.md).

## When observations disappear or arrive late

- [Public prints and queue assumptions](auto/event_depth/README.md) walk from a touch to sufficient timely volume under two side conventions.
- [Overflow and sampling changes](auto/launch_clock/README.md) test seven probability forecasts and isolate a feature that tracked collector behavior.
- [Spot activity before a derivative exits](auto/expiry/ROTATION.md) compares volumes and basis with earlier windows.

Для редкого потока сначала проверьте покрытие, задержки и смысл меток. Пропажа из списка может означать переполнение окна. Сделка по цене заявки сама по себе не подтверждает исполнение.

[Follow the transfer of 15 source comparisons](auto/contrasts/README.md). A full peer mean beat the initial subset in all four months, then failed the second study's threshold. The report includes all 120 subsets, the no-peer control and an algebraic check for duplicate features.
