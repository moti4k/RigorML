# How much of the remaining time should this experiment get?

[Home](README.md) · [Runnable project](AUTO.md) · [Studio](STUDIO.md) · [Two policy tests](benchmarks/system/auto/allocation/README.md)

A result due tonight and a month-long research project need different experiments. Start by agreeing on what earns the extra compute. Protect the current best solution, final refit, independent test and delivery window. Spend the rest on alternatives that could change the decision.

## Give the agent a usable brief

> We submit at 18:00 UTC on Friday. We have twelve active hours on the workstation. Leave two hours for the final refit, replay and upload. Optimize log loss. Another 0.002 matters if prediction still fits 20 ms. Give a new method one full pilot. Allocate the rest yourself.

Use `python -m rigorml auto brief "Your goal" --purpose competition`. The response includes `budget_questions`. The agent should ask only about unknowns that would change the run. A market study also needs enough later sessions to test receipt time, execution assumptions, costs and abstention. For deployment, include a rollback path and peak memory during serving. For a small fix just reproduce it.

| Decision | What to set |
|---|---|
| Maximum quality | `mode: maximum` or the original `quality` starts with the largest expected gain in the selected portfolio. A slow fit can displace several cheap ones. |
| Balanced | `mode: balanced` starts with expected gain per second, including protected continuation costs. |
| Deep | `mode: deep` starts selected protected paths before isolated trials so slow starters can reach a meaningful test. |
| Adaptive | `mode: adaptive` favors one follow-up to a measured win if the last two attempts did not already use that branch. It then prefers a branch with no previous attempt, breaking ties by expected value. |
| Early answer | `mode: fast` schedules one short positive-value fit. Required work has priority. |
| Manual | `mode: manual` includes only required experiments. Set per-branch ceilings with `branch_caps` in seconds. |
| Non-negotiable pilot | Mark `required: true`. Give each mandatory comparison a distinct branch. A conflict returns `resolve-required` or a contract error. |
| Continue through a slow start | Set `after_pilot` to a preceding job ID. A completed or measured job unlocks the continuation, even on a loss. A stopped or failed job keeps it closed. |
| Require a pilot win | Set `after_win` to the pilot ID. A clear paired development win unlocks this item. Failure, uncertainty and mere completion do not. |

For [early ranking checks](FIDELITY.md), pin development scores with `--screen` and `--screen-sha`. Only opt in after measuring how well the small experiment represents the large one. Use one transition type per dependency. A conditional job can compete for remaining time once unlocked. Price an essential comparison as one required job if its whole budget must be available from the start.

Compare a [continuation forecast](HORIZON.md) with the simple validation order in a separate log. Price any deliberate collection of complete trajectories. Only previously unseen tasks can test a change to the allocation strategy.

## Compare search intensity

```bash
python -m rigorml auto brief "Forecast demand" --intensity adaptive --budget-minutes 180
python -m rigorml auto allocate examples/allocation/study.json --compare-modes
```

The brief records the preference. Put the matching mode in the actual plan. The preview compares five starting queues at one clock reading with one active budget and one reserve. It creates no job. Modes can agree. Balanced, deep, adaptive and maximum change **ordering within the feasible portfolio**. They never add time, relax a required pilot, force a weak option into the portfolio or authorize additional hosts. Manual caps continue to apply. Use protected paths for indispensable slow trials. If a new idea warrants changing the plan, pin a new version carrying the remaining budget. A ranking policy is a hypothesis about search efficiency. Compare final task performance before treating any one order as superior.

## Inspect an allocation

```bash
python -m rigorml auto allocate examples/allocation/study.json
```

The [worked specification](examples/allocation/study.json) includes a CPU control, a new hypothesis inspired by conservation, an optional scale-up and a small laptop fit. Replace all example prices, probabilities and hosts with your estimates. Add `"deadline": "2030-07-12T18:00:00+00:00"` with the actual cutoff. The search allowance is the smaller of active time left and wall time to delivery, less `reserve_seconds`. All times are seconds. Include preparation and shutdown in the request. Each task must fit its named machine, including RAM and per-device VRAM in GiB.

The planner schedules one job at a time. Each wave offers at most one option per branch. Run only the first item, charge its actual cost, then recalculate. The remaining items are tentative. Use one coordinator and one externally saved latest receipt. Replaying a stale receipt, copying a wave to a different directory or using independent coordinators can double-spend a budget.

- Give every candidate a unit of benefit common to this decision. For example, use the expected reduction in log loss **if successful** as `upside`. A three-hour fit at 20% × 0.015 can beat three one-hour fits at 50% × 0.001 each. Set `downside` when an unsuccessful bet incurs a measurable additional loss. Estimates add across branches. Group highly correlated substitutes in one branch.
- The optimizer subtracts estimated downside times the loss probability. A fallback `prior_win` is an assumption and treats the entire remainder as loss for that penalty. The scheduler solves a multiple-choice knapsack with up to 4,096 cost bins. Optional costs round up. An oversized batch can leave some time unused. Divide a large search into waves of up to 256 alternatives.
- Record research and diagnosis as explicit tasks if charged against the active cap. Reserve enough time for independent checks. No budget implies no permission to consume unlimited hours or buy resources. Host capacities are supplied estimates. Use [Studio](STUDIO.md) for admission, live usage and remote placement. The allocator itself neither reserves hardware nor enforces spend or memory limits.

## How to read the estimated probabilities

`history` can be `bundled`, `local` or `blind`. Blind skips the entire database. Local reads only an optional `--ledger PATH --head SHA256` from [paired comparisons](benchmarks/system/IDEAS.md). Bundled adds [606 trial comparisons](ml_system/auto/comparisons.json) from 39 prior tasks. Supply related dataset names and report identifiers in `exclude`. For blind competitions also follow applicable restrictions on papers and code.

Match the exact metric, direction, domain, versioned baseline and method. Remove the current family and known aliases. With normalized fit-only traits, weight by feature overlap times exp(−4 × mean absolute difference). Without traits every eligible family has weight one. Average votes within each family, including inconclusive results. A win must beat the practical margin plus the paired half-width. A loss is symmetric. Smooth the three counts by adding 0.5 each. Fewer than three families or less than two units of weight returns no estimate.

These are frequencies of a **development comparison** clearing a threshold. They have no verified calibration for future tasks, returns or live trading. A paper, rank or source reputation supplies no votes. Incompatible contexts, including market contexts without matching local history, fall back to explicit assumptions. The ordinary planner displays the evidence and uses the stated assumptions. Only `"use_estimates": true` lets the estimates change priority. [Both allocator challenges](benchmarks/system/auto/allocation/README.md) fell short of promotion.

## Run one bounded CPU job

Use a fresh private directory and an existing Auto table card with `log_loss` or `rmse`. This small example sets a single CPU worker. The time allowance includes startup.

```bash
d=$(mktemp -d)
python examples/arena/make.py "$d"
python examples/allocation/table.py "$d/train.csv" examples/arena/card.json "$d/plan.json" \
  --active 1600 --reserve 600
python -m rigorml auto allocate "$d/plan.json" --save "$d/wave.json" > "$d/receipt.json"
token=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt"])' "$d/receipt.json")
python -m rigorml auto launch "$d/job" "$d/wave.json" "$d/train.csv" examples/arena/card.json \
  --expect "$token" --host local
python -m rigorml auto allocate "$d/plan.json" --previous "$d/wave.json" --expect "$token" \
  --result "$d/job/result.json" --save "$d/next.json"
```

`launch` requires a trusted checkout on a POSIX host. It checks the wave receipt, host label, time left, task family, metric and exact hashes of the card and data. It runs only the bundled CPU entry point. The local marker prevents replay of identical wave bytes in the same directory. The watchdog stops the fit process group at the task limit. The resulting `completed` record means that predictions were frozen. Inspect `job/run/choice.json` and `job/output.log`. Keep the printed launch receipt for [final verification](AUTO.md#first-project) of the chosen run. No score is opened automatically. The table helper prices separate runs of Card and Quality with **the same trial cap**, unlike the 8 versus 11 slots used in the policy study.

Other candidates use the project's own trainer, resources and grader. Supply a JSON result with `wave` (previous receipt), `id`, actual `seconds` rounded up and `status` of `failed`, `stopped`, `completed` or `measured`. For `measured` also include `comparison` with the complete matching `paired-development` record. A receipt detects edits, it cannot establish that an external measurement is truthful. Independently validate the predictions and keep the latest ledger head outside the run. Replace a changed plan with a new version carrying only remaining time.

## Protect the first meaningful result

Ask what could change the decision. For a stateful learner it may be one complete long sequence after warm-up. For a product classifier with few positive groups, a longer fit cannot supply missing groups. For a strategy with uncertain fills, check receipt times and the number of eligible events before fitting a larger network. Keep the solver free to choose a different test.

Use [a worked series plan](examples/allocation/long.json). The numbers are illustrative estimates. This command compares initial allowances without booking hardware, saving a runnable wave or extending an existing deadline.

```bash
python -m rigorml auto allocate examples/allocation/long.json --compare-hours 1 6 24
```

| Possible allowance | What the first wave can support | Proposed time |
| --- | --- | ---: |
| 1 hour | Short context check | 30 min |
| 6 hours | Throughput check, warm-up, then long memory | 4 h 35 min |
| 24 hours | Long path and a separate independent attempt | 16 h 35 min |

All three keep 15 minutes for delivery. Increasing hours only changes a hypothetical active budget. A fixed earlier deadline, hardware ceiling or branch limit still wins. The example contains no data or runnable trainer.

Add `"protected_paths": [["check","warmup","long-memory"]]` to the plan **before** the first wave. Use distinct jobs in a single branch. Each subsequent job names its predecessor in `after_pilot`. Enter the whole expected benefit on the first job. Set `required` on that job only if the comparison is essential. The planner checks the cost and host of every remaining stage, including later devices. `planned_seconds` includes the full path. The current job's `seconds` still limits only that stage. Record its actual time, then issue the next wave. Do not execute a second item from the old quote.

Once started, remaining stages take priority even after a weak score. Failed or stopped stages release the commitment. If an overrun prevents finishing a committed path the planner requests resolution. Keep the release reserve intact. Paths are planning commitments, not reservations on a machine. Mark a failed parity check as failed. Use ordinary optional continuations for ideas where cheap evidence is sufficiently reliable.
