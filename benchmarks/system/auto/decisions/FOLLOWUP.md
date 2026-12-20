# Where a promising experiment can fail

[Decision replay](README.md) · [Study design](PROTOCOL.md) · [Training allocation](../../../../HORIZON.md) · [Recovery](../../../../CHECKPOINTS.md)

The three questions here are independent. If the newest inputs are unavailable at prediction time, start with the clock audit. If many training runs compete for two slots, inspect the challenger. If a training job may move, verify a checkpoint on the destination first. All studies use familiar development data.

| Decision | Tool | Recommended action |
| --- | --- | --- |
| Can a report delay stand in for stale inputs? | [Audit both clocks](#audit-both-clocks) | Refit at the actual cutoff. The proxy missed by over 1% in 8 of 9 cases for the fixed blend. |
| Can I use a partially observed day? | [Check each lead](#check-each-lead) | Compare a fresh lag against the shared lag at every relevant delay. |
| Should I finish the current runner-up? | [Check the second finalist](#check-the-second-finalist) | Keep the current ranking available. Historical advice deteriorated with a longer pilot. |
| Can I resume a recurrent model? | [Move a running experiment](#move-a-running-experiment) | Try a mid-sequence interruption and compare against a continuous run. |

## Audit both clocks

In one scenario the evaluation scores arrive late while the model gets fresh inputs. In the other, observations themselves arrive late. With a one-hour or 24-hour delay, the latest fully resolved daily block is the same. The features and eligible training labels can still differ by 23 hours.

From a checkout, use the [UCI files](../BOOST.md#reproduce-these-development-results) and a fresh output directory. The explicit zero turns off the separate within-day update so that both reports forecast from the same origin.

```sh
out=$(mktemp -d)
python -m examples.research.boost_development /path/to/uci "$out/now" long560 --label-delay-hours 0 --blend-delays 0 1 4
python -m examples.research.boost_development /path/to/uci "$out/late" long560 --label-delay-hours 1 --blend-delays 0
python -m rigorml auto delay-audit "$out/now/long560.json" "$out/late/long560.json" \
  --panel ridge linear_mean hist hist_season --pilot 8 --omit 7 --projection
```

The audit checks the data and code digests, package versions, settings, origin times, lead masks, pooled scores and resolved block counts. Use reports generated with the same trusted trainer. A digest cannot establish that an external trainer respected its declared cutoff. Omit `--projection` when the two reports lack the matching delayed weights. The model panel must include only forecasts whose own internal weighting is independent of the block feedback clock.

**Percentage change in pooled RMSE of the equal Ridge and histogram blend when refitting, relative to delaying scores alone.** Positive values mean the fresh-input proxy underestimated the error. All later 56 days were retained. Bike Sharing has 1,340 observed hours, the others 1,344 each.

| Data | 1 hour | 24 hours | 96 hours |
| --- | ---: | ---: | ---: |
| Bike Sharing | +3.55% | +12.18% | +23.41% |
| Appliances | +0.42% | +2.35% | +1.27% |
| Seoul | +1.49% | +2.10% | +5.41% |

For switching rules, inspect both components of the change. First apply the proxy's decisions to the refitted scores. Then recompute the decisions using only the refitted history. On Seoul at 24 hours, rolling selection gave changes of −21.80 and +23.82 RMSE respectively. Looking only at the sum would hide two large, opposite effects. The intermediate comparison uses information unavailable under the true delay. It is an explanation of the replay and cannot be deployed.

The [previous clipping idea](README.md#which-part-of-the-blend-helped) still improved the pooled projection in eight of nine refit comparisons. It beat 50/50 in only two. Use both controls.

## Check each lead

Suppose a forecast is issued at hour t. Values at t−d or later are unavailable. For lead j starting at zero, a daily offset k is legal when j−24k < −d. Choose the smallest legal value, `k = floor((j + d) / 24) + 1`. At d = 1, the first 23 leads can use yesterday. The final lead must go back two days. The old shared offset uses two days for all leads.

Two optional switches on the long-study command correspond to the series card fields `lead_lags` and `partial_fit`.

- `--lead-lags` chooses both daily references per lead. Weekly anchors stay fixed.
- `--partial-fit` admits already observed labels from the last incomplete training period. It purges the other rows before retrieving labels. Feedback for model choice still requires complete periods.

**Change from the original delayed fit**, in percent of pooled RMSE for the same equal blend. Lower is better. The four settings per case form a paired two-by-two experiment.

| Series | Hours late | Original RMSE | Per-lead only | Partial fit only | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bike Sharing | 1 | 87.817 | −2.93% | −0.89% | −3.82% |
| Appliances | 1 | 405.742 | −0.14% | −0.34% | −0.66% |
| Seoul | 1 | 403.618 | −4.12% | +1.98% | −2.91% |
| Bike Sharing | 12 | 89.288 | +0.23% | −1.01% | −1.65% |
| Appliances | 12 | 400.721 | +0.28% | +0.23% | +0.23% |
| Seoul | 12 | 432.116 | −1.55% | +0.29% | −1.58% |

The per-lead lookup passed the directional check at one hour and failed it at 12 hours. The one-hour gain survived each seven-day deletion on both bike series. On appliances some deletions reversed it. Full-day delays and zero delay give identical feature and label grids across the two switches in the negative-control tests.

**Exploratory component check.** The new lookup improved Ridge in all six settings and the tree in three. Applying it to Ridge alone improved the blend in all six recent settings. On 32 earlier days the blend improved in four, with losses of 0.03% and 0.26% on Bike Sharing. These earlier days were part of the training histories. Keep both switches opt-in and test at the actual delay. Do not select a deployment rule on either of these periods.

[Delayed labelling evaluation](https://link.springer.com/article/10.1007/s10618-019-00654-y) motivates distinguishing feedback from issue time. [Real-time nowcasting](https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp1564.pdf) motivates evaluating the information actually released by that time. The daily lookup and the two-factor comparison are local implementations.

## Check the second finalist

Use the [horizon input format](../../../../HORIZON.md#use-your-own-curves) with a strictly positive loss to minimize. The tool reads two current checkpoints and complete historical trajectories. It protects the pilot leader. For each potential partner it asks how often one of the two would have reached a low final loss. The [exact rule](PROTOCOL.md#if-we-can-finish-only-two-runs) gives each historical family a vote after averaging its seeds. Explicitly exclude related datasets. Use a matching design and leave current endpoints outside the input.

```sh
d=$(mktemp -d)
pin=$(python -m benchmarks.system.auto.horizon.example "$d")
python -m rigorml auto challenger "$d/pilot.json" --history "$d/history.json" \
  --expect "$pin" --save "$d/advice.json"
```

An optional `--budget` JSON file supplies `remaining_seconds`, `reserve_seconds` and `finish_seconds`, a map from every method to its estimated remaining cost. Include restart and validation time. For example, with 900 seconds left and 180 reserved, the two runs together must fit in 720 seconds. The command abstains if no pair fits or fewer than five historical families remain. With no budget it compares equal slot counts only. No job is scheduled or stopped.

Review `next_by_score`, `next_without_similarity` and the historical harms alongside the proposed pair. The warnings flag a higher average loss or a reversal after removing one historical family while holding the selected pair fixed. A selected pair still needs a fresh evaluation.

| Pilot updates per model | Policy | Misses out of 38 | Mean relative gap | Worst task | Estimated fit CPU |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | Two current leaders | 18 | 30.87% | 205.40% | 135.0 s |
| 64 | Leader and strongest improvement | 15 | 25.74% | 201.18% | 167.7 s |
| 64 | Historical pair | 12 | 22.67% | 201.18% | 143.1 s |
| 256 | Two current leaders | 12 | 7.36% | 40.38% | 347.2 s |
| 256 | Leader and strongest improvement | 11 | 9.06% | 107.29% | 349.6 s |
| 256 | Historical pair | 14 | 13.61% | 107.29% | 311.6 s |

A miss means the better finalist at 1,024 updates had over 1% higher development log loss than the best of eight. Each task contributes one mean over two seeds. The CPU estimate adds the full runs for the selected pair to the six other prefixes. It excludes validation, transfer and startup. Earlier fits and continuations were timed in separate runs.

**Why the default stays put.** At 64 updates the proposed rule won on six tasks, tied ten and lost three. Omitting FordA turned the 8.21 percentage point mean advantage into a 2.75 point disadvantage. Average raw log loss increased by 0.01087. At 256 updates it lost on six tasks and won on one. Similarity weighting changed zero pairs across the two pilots. The acceptance condition failed. All choices remain advisory.

[Hyperband](https://www.jmlr.org/papers/v18/16-558.html) motivates the budget trade-off. [Learning to Rank Learning Curves](https://proceedings.mlr.press/v119/wistuba20a.html) suggests studying ranks across partial trajectories. [Freeze-Thaw Bayesian Optimization](https://arxiv.org/abs/1406.3896) motivates reversible continuation. The policies tested here use the recorded loss curves and do not reproduce those algorithms.

## Move a running experiment

The [small GRU drill](../../../../examples/research/resume_gru.py) uses the pinned Seoul CSV, CPU float64, a one-hour prediction and an already observed lag. Its only purpose is restart parity. It trains on days 2–97 and checks predictions on days 98–105. The model, Adam state, scheduler, hidden state, position within the day, sampler, permutation and Torch random stream travel together. The example uses PyTorch and one CPU thread.

```sh
d=$(mktemp -d)
f=examples/research/resume_gru.py
python "$f" /path/to/uci/560.csv "$d/full.pt"
python "$f" /path/to/uci/560.csv "$d/part.pt" --until 37
python "$f" /path/to/uci/560.csv "$d/restart.pt" \
  --resume "$d/part.pt" PART_SHA256 --reference "$d/full.pt" FULL_SHA256
```

Replace the two digests with the receipts printed by the first two runs. Keep them separately. Only load trusted files. For a transfer, resume on the other host through step 62, then return that checkpoint and its receipt for steps 63–96. All three invocations need the same script and data.

Same-host restart matched all inspected state exactly. A Mac with PyTorch 2.9.1 handed step 37 to Linux with PyTorch 2.8.0, then resumed at 62 on the Mac. The maximum final prediction difference was 2.22 × 10⁻¹⁶, below the recorded 10⁻⁸ tolerance. Discrete states matched. This does not cover GPU training, arbitrary software upgrades or a week of uptime. See [PyTorch checkpoint guidance](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

## Recompute the public evidence

From a checkout, these commands use development summaries only.

```sh
python -m benchmarks.system.auto.decisions.clocks
python -m benchmarks.system.auto.decisions.earlier --verify
python -m benchmarks.system.auto.decisions.partners
```

The [clock files](clocks) store shared masks, model scores, report digests and the software versions. The current fits used NumPy 2.2.6. Earlier immediate fits used NumPy 2.5.5. All 2,496 shared control scores at zero delay agreed within 1.4 × 10⁻¹². The [component files](components) hold daily sums of squared errors. The review checks the recent period against the factorial controls before reporting the earlier results. The partner replay uses only the pinned TRAIN curves. No held-out contest or new agent comparison was run.

### Refit from the pinned exports

The following bash example rebuilds the two clock studies with the installed trainer in a new directory. It uses only one training process at a time. Version and timing differences can change the report digests. The replay compares the shared scores before accepting an archive.

```bash
data=/path/to/uci
out=$(mktemp -d)
cases=(long275 long374 long560)
fit_clock_study() {
  python -m examples.research.boost_development "$data" "$1" "${cases[@]}" "${@:2}"
}
fit_clock_study "$out/matched" --label-delay-hours 0 --blend-delays 0 1 4
for lag in 0 1 24 96; do
  fit_clock_study "$out/reports/$lag" --label-delay-hours "$lag" --blend-delays 0
done
for lag in 1 12; do
  fit_clock_study "$out/arms/$lag/control" --label-delay-hours "$lag"
  fit_clock_study "$out/arms/$lag/lead" --label-delay-hours "$lag" --lead-lags
  fit_clock_study "$out/arms/$lag/partial" --label-delay-hours "$lag" --partial-fit
  fit_clock_study "$out/arms/$lag/both" --label-delay-hours "$lag" --lead-lags --partial-fit
done
python -m benchmarks.system.auto.decisions.clocks --reports "$out" --output "$out/archive"
for case in 275 374 560; do
  python -m benchmarks.system.auto.decisions.earlier "$data" "$case" "$out/$case.json"
done
```

The two replay commands without input paths above always check the published files. The refit commands write to the new directory, leaving that evidence untouched.
