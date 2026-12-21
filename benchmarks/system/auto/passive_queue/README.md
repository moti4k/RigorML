# How much volume could have reached a passive bid?

Use the local replay when you have separate timestamps for events and their receipt, full best quotes with sizes and a signed trade feed for **one** binary contract token. This is a scenario comparison. It cannot determine your place in the queue, attribute executions to your account or recover hidden orders.

```sh
python -m rigorml auto passive-queue benchmarks/system/auto/passive_queue/example.json
```

The [fictional tape](example.json) contains four independent bid decisions. One bid moves before arrival and one observation lacks coverage. When we ignore volume ahead, two bids clear in full. With the full displayed quantity ahead the first clears five units and the second clears only two. The seven units with observable marks lose 0.01143 of payout per unit on average when valued at the later bid. No fee, impact or execution assumption turns that number into realized cash.

## Input contract

Supply exactly the keys in the example. All clocks are integer milliseconds on one time base. All prices use integer ticks of payout and all quantities use the same integer unit, including `size`. Optionally pin the input file with `--expect SHA256`.

| Key | Contents |
| --- | --- |
| `books` | Rows of `[receipt, event, bid, bid quantity, ask, ask quantity]`. Pass invalid or empty states with zero fields so stale quotes cannot carry through them. |
| `prints` | Rows of `[receipt, event, price, quantity, sign, print ID]`. The sign is −1 for a seller taking bids and +1 for a buyer taking offers. |
| `decisions` | Strictly increasing decision times. Keep all eligible moments, including those with no later activity. |
| `payout_ticks`, `size` | Positive payout scale and requested quantity. |
| `delay_ms`, `ttl_ms` | Time to arrival, then time resting at the proposed price. |
| `mark_ms` | Time from decision to the common mark. It must cover the delay plus the order lifetime. |
| `max_age_ms` | Maximum age since the quote event, including transport delay. |

Sort each token independently. The [PMXT archive](https://archive.pmxt.dev/docs/v2-data-overview) separates event and receipt clocks. A full book and an incremental update may differ even within a second. If both are present, measure agreement at decision, arrival and mark separately. The last two are future diagnostics. Use only decision-time comparisons for features. Keep the token and price convention fixed. Never double-count the opposite binary token as an independent match.

Give each print a stable ID. A transaction can have several fills. If forced to group by transaction, call that a separate sensitivity and retain its discarded count. The first receipt wins. Conflicting reports with the same first receipt are discarded. If multiple observations of a book have the same receipt time, the latest event wins. Ambiguous ties, reversed clocks and an invalid last state make that observation unavailable. Keep each continuous recording session separate.

## Interpretation

1. Freeze the last bid received strictly before the decision. Observe the last full quote strictly before arrival and expiry. Require both fresh states and prints bracketing the interval. This weak coverage check can select active periods. Audit gaps independently.
2. Count a different best bid at arrival as a moved scenario with zero clearance. The original limit could have joined a deeper queue or been rejected. Orders that move after arrival remain fixed at their original limit.
3. For an unchanged bid count only opposite prints at exactly that price, with both clocks strictly after arrival and at or before expiry. Compare zero, half rounded up, and all displayed size ahead at arrival. `full_extra_100ms` excludes prints from the first 100 ms of the same window. No cancellations ahead or queue replenishment are inferred.
4. Unknown outcomes remain separate from zero clearance. For volume `V`, queue assumption `Q` and requested size `S`, clearance is `min(S, max(0, V − Q))`. Each row is an independent counterfactual. Overlapping rows can consume the same volume. Do not sum them into a portfolio.
5. The complete scenarios report changes from the limit to a later midpoint and displayed bid. The quantity-weighted bid comparison includes partial amounts too. Bounds retain observed marks and allow each missing exit anywhere from zero to the full payout. They cover known cleared quantity only. They are unrelated to confidence intervals. Check actual exit depth, fees and inventory separately.

Use `ml_system.auto.queue_evidence.TokenTape` for arrays with separate print keys. For a probability model, compare the empty and displayed queue labels against separate historical base rates. Include moved quotes in the denominator. Train on earlier dates with a gap and use [paired forecast evaluation](../forecast_value/README.md) to separate broad improvement from gains on stale or conflicting observations. Keep both sides of each market together.

For actual execution, use an authorized offline export of [user order and trade updates](https://docs.polymarket.com/api-reference/wss/user). Reconcile partial quantities, cancellations and final status with the [execution audit](../execution/README.md). Never submit credentials to a replay.

## Can fresh depth change which bids clear?

A stable price can hide a rapidly changing queue. Check both directions of the change in labels. In this example both methods predict one complete order, yet they disagree on both opportunities.

```python
from ml_system.auto.queue_evidence import depth_revision

audit = depth_revision(
    [12, 10], 5,
    snapshot=[[10, 9, 47, 7], [20, 19, 49, 9]],
    update=[[13, 12, 47, 10], [24, 21, 49, 4]],
    arrival_ms=[15, 25],
)
assert audit["original_complete"] == audit["revised_complete"] == 1
assert audit["added"] == audit["lost"] == 1
```

Pass the same future opposing volume and requested size to both scenarios. Each depth row is `[receipt, event, bid, displayed quantity]`. Join exactly one unambiguous update at the same top bid for each intent. Both times must advance strictly and still precede arrival. Require a consistent level replacement convention. Never treat a size increment as the whole queue. Exclude removed levels and track how many rows could not be paired. A later observation may change the evaluation label, but cannot be a decision feature.
