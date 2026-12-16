# Can dispersion alone predict who lands in the tails?

A high-volatility asset can be unusually likely to finish at **either** extreme without a predictable direction. We forecast the probability of each return quintile in [M6](https://github.com/Mcompetitions/M6-methods/tree/10c553f7a5ffbaf53971ca48ea982b2c0dd952ed). We assumed zero drift throughout. No entrant forecasts went into our models.

**The prespecified model beat the uniform forecast in 11 of 12 rounds.** In a separate check on four months of crypto prices it won three times. A simpler idea found afterward [missed its replication criterion on expiring contracts](../expiry/README.md).

[Protocol](PROTOCOL.md) · [Symbol check](IDENTITY.md) · [Transfer](TRANSFER.md) · [All scores](results.json) · [Reference checks](reconciliation.json)

## Try it on your own panel

From the checkout, with NumPy installed, use a fresh output name.

```bash
python -m rigorml auto rank-risk examples/auto/rank-risk.csv ranks.json --as-of 2025-01-06 --relative
```

The example is synthetic. Supply a CSV with columns `date,item,value` and one positive value per member at every observed date. The last 60 changes through the specified date are used by default. Rows after the cutoff cannot alter the forecasts. The file hash includes them. Align the clock, choose members known at that time and check for entirely absent dates separately. Resolve exits and missing values explicitly. Use `--groups` to choose an equal group size partition compatible with the item count.

Read rows in `items` order and columns from lowest to highest realized return. The forecasts are symmetric. A high probability in the last column also implies a high probability in the first. There is no recommendation to buy that item. Save the receipt outside your run. For each later horizon, align the realized returns in the same item order. Use `observed` and `rps` from [rank_risk.py](../../../../ml_system/auto/rank_risk.py) to score each table. Freeze the horizon before comparison. This model assumes stable covariance up to a common scale across the horizon. Test that assumption on your own data.

## Results

Lower ranked probability score (RPS) is better. Each decision contributes equally. M6 spans March 2022 through February 2023. The second sample contains 108 daily outcomes on ten previously studied spot assets, split across September 2023–2026. Its universe contains survivors.

| Method | M6, 12 rounds | Spot, 4 months |
|---|---:|---:|
| Uniform | 0.160000 | 0.160000 |
| Independent volatility | 0.158430 | 0.161069 |
| Half joint, registered primary | 0.156663 | 0.159569 |
| Fully joint | 0.156146 | 0.158828 |
| Independent after subtracting the daily or hourly cross-sectional mean, exploratory | 0.156136 | 0.158589 |

On M6, sharing half the variance improved the average loss by 0.003337 versus uniform. Omitting any quarter left the gain positive. A circular three-round block bootstrap gave a sensitivity interval of 0.002037 to 0.004687. There are only twelve rounds. The biggest reversal was round six, losing 0.000400. Removing partial days with fewer than 90 observed quotes from training gave 0.156664. The crypto replication lost to uniform in September 2026.

**An extra parameter that cannot help here.** After freezing, we read the [third-place method](https://github.com/sebrad/M6) and [adaptive volatility research](https://arxiv.org/abs/2303.01855). A multivariate Student draw from a centered Gaussian can be made by multiplying the entire vector by a positive random scalar. That operation preserves every rank. Adding different conditional means would break the argument. We confirmed identical probabilities for the shared-scale change on both panels.

**A simpler control that matters.** Removing the same daily change from every member shifts the joint simulation by one common amount per draw. It cannot change the ordering. It *does* change individual risk when simulating independently. That inexpensive control closed the observed gap here. With [16 additional seed schedules](seeds.json), joint won nine times on the same M6 periods. The mean paired difference was smaller than 0.000001. Treat the two variants as unresolved. See [derivation and timing](MECHANISM.md) and [ablation](mechanism.json). Use `--relative` for the extra comparison.

## What was independently checked

The [authors' study](https://arxiv.org/abs/2310.13357) separates the forecast and investing tracks. We used the former. Recomputed 2,687 team-periods. All 2,423 with paper references agreed with the original R workspace to within 8.33 × 10⁻¹⁷. The 264 unpaired periods were inactive. Comparing only the spreadsheet would leave 68 discrepancies larger than half a unit in the fifth decimal. The largest spreadsheet difference was below 0.0000055. We used the archived underlying values to resolve those discrepancies.

The archived first forecast score is 0.15645. The prespecified 0.156663 is worse. The fully joint alternative scored lower in this historical replay. The competition had already closed, the adjusted series can be revised, and the alternative was selected for discussion after grading. There is no official placement, prospective trading test or evidence of profit.

## Reproduce

Use the [paper archive](https://github.com/Mcompetitions/M6-methods/tree/10c553f7a5ffbaf53971ca48ea982b2c0dd952ed/IJF%20paper) for local replication under its applicable terms. The authors supply files to reproduce the study. We found no blanket reuse license. No underlying records, individual forecasts or participant identities are bundled. The separate [spot panel](../factor/README.md) uses public archives with pinned digests. The [Numerai data terms, section 4.2](https://numer.ai/terms), restrict use to participation. No Numerai model was trained.

Run from the RigorML checkout. Use NumPy, pandas and threadpoolctl. The reference comparison additionally needs rdata 1.1.0. Use the root price and template files first. The reconciliation alone reads the three paper files listed in [reconcile.py](reconcile.py). On the original Mac, each of freeze and audit took about two seconds on one thread. Store the printed SHA-256 separately before grading.

```bash
git clone https://github.com/Mcompetitions/M6-methods.git m6-input
git -C m6-input checkout --detach 10c553f7a5ffbaf53971ca48ea982b2c0dd952ed
python -c 'from pathlib import Path; from benchmarks.system.auto.factor.fetch import get; get(Path("spot"))'
python -m benchmarks.system.auto.m6.study m6-input spot locked.json
python -m benchmarks.system.auto.m6.study m6-input spot locked.json --audit SHA256
python -m benchmarks.system.auto.m6.reconcile m6-input
python -m benchmarks.system.auto.m6.mechanism m6-input spot
python -m benchmarks.system.auto.m6.seeds m6-input
```

The original lock predates the optional CLI flag. A second freeze under published code produced identical forecasts and grades, with a different code hash. Compare loss tables across machines. The local receipt binds the predictions and source under that checkout. To verify the saved summaries offline, run `python -m benchmarks.system.auto.check_finance`.
