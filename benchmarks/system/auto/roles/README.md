# Should another researcher get the next turn?

We gave each arm three Codex calls, four development checks and two final evaluations. In this small experiment **the team beat the continuing RigorML session on one task and lost on the other**. Plain Codex had the lowest observed loss on both. Its advantage over the RigorML solo fit on the second task is uncertain. We keep the independently written reference and leave delegation optional.

| Two fresh simulated tasks | Plain Codex | RigorML solo | RigorML team | Team gain vs solo, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| A · coupled sensors, RMSE | **0.247371** | 0.263413 | 0.260891 | +0.002521 [0.000803, 0.004196] |
| B · defect probability, log loss | **0.470106** | 0.470440 | 0.477611 | −0.007171 [−0.011098, −0.002828] |

Both losses are lower-is-better. Gains subtract team loss from solo loss. Each final covers 64 new lots of 24 items. The team improved on 47 lots on A and 20 on B. The [paired analysis](../../../../ml_system/paired.py) recomputes each global metric over 2,000 resampled sets of whole lots. Intervals describe sampling uncertainty conditional on these programs. They omit between-session variance, multiple tasks and uncertainty about the generator. One run per condition on two artificial tasks cannot identify a generally better agent.

## What was equal?

All conditions used the same two task descriptions, [fit summaries](tasks.py), requested model, effort, release of Codex CLI, CPU environment, time and token caps. No fixed menu of algorithms. Each call produced original code for both tasks. We enforced three calls and at most 240 seconds per call. Each arm could use 72,000 gross tokens including up to 18,000 output tokens. Eligibility was checked after responses. A hosted turn can exceed a limit before its counts arrive. The 15 CPU second and 25 wall second caps apply to each model evaluation, including imports. Different methods may fit different numbers of internal models. We did not equalize FLOPs.

| Measured | Plain | Solo | Team |
| --- | ---: | ---: | ---: |
| Contexts | 1 | 1 | 3 |
| Gross tokens | 34,220 | 36,071 | 35,584 |
| Cached input | 21,401 | 22,411 | 0 |
| Output | 1,331 | 1,534 | 1,643 |
| Agent seconds, summed | 42.32 | 47.01 | 48.81 |
| Worker CPU seconds | 8.91 | 8.94 | 9.15 |

Seconds exclude human review, coordinator time, transport to the worker and subsequent replays. Counts describe observed use under equal **caps**. They do not measure dollars. We verified per-turn deltas against the CLI's turn totals in the private run. No raw session transcripts or machine identifiers are needed for the published audit.

1. For [plain](plain/2.txt) and [solo](solo/2.txt), one researcher continued its own thread, received development losses after each proposal and submitted a final script. Solo received the [entry skill](https://github.com/moti4k/RigorML/blob/1764c3b2565bb95f29a9a3f4ed14b1fa61a4fd80/skills/using-rigorml/SKILL.md). Plain received no RigorML guidance.
2. In [team](team/2.txt), two independent sessions proposed [mathematical](team/0.txt) and [empirical](team/1.txt) approaches. A fresh lead saw both scripts and their development losses. Each team session had the same entry skill. The second researcher worked independently, so the team had less sequential feedback. Role, context and feedback effects are confounded.
3. The completed comparison used GPT-6.3 Astra with low reasoning effort and the same compact response request. In the [earlier high-effort feasibility round](feasibility.json), both single-researcher sessions reached the 240-second timeout. The mathematical specialist responded after 140.13 seconds. Usage is unknown for the two aborted turns. No predictor was graded in that round. We changed the effort and brevity request, registered fresh lots and started new threads. No earlier answers or labels carried over. This does not compare the two efforts.
4. CLI calls ran in fresh directories in read-only mode with shell, web, hooks, integrations and delegation disabled. We checked the JSON event streams for tool activity. Only text and fit summaries went to the model. Reviewed predictors ran in a separate Linux process under bubblewrap with isolated namespaces, no host home or network, a single pinned CPU and 3 GiB address-space limit. The predictor received only training arrays and an unlabeled query. The host retained the grader and labels. Do not use this experiment as a security boundary for adversarial code.
5. The [design](design.py) rotated arm order across rounds. The development fit used 80 lots, with 32 different lots for checks. Every [final program digest](before2.json) was frozen before grading any final predictor on 64 held lots. All final fits used the 112 development lots. The program and receipt hashes detect modifications relative to a retained copy. Independent timestamps and backend model attestations are unavailable.

## Why might delegation fail?

All final programs independently used relative angles and the difference between case and reference temperatures. Their agreement left little conceptual diversity. Plain also used logarithms of amplitudes on A. The guided fits still used raw reference temperature on B. A participant can rediscover a useful symmetry while keeping features that break it.

We ran a separate [post hoc sensitivity check](stress.py) after seeing the losses. Multiplying both planar readings by 1.8 changed the median absolute prediction by 0.0525, 0.0894 and 0.0846 for plain, solo and team respectively. Adding one unit to both temperatures yielded median changes of 0, 0.00944 and 0.00473. [Measurements](stress.json) include the 95th percentiles. The original prediction half was rechecked after appending perturbed rows. This distinguishes behavior, without attributing the score difference to one feature. These probes should be frozen on development data for future tasks before drawing conclusions.

## Reproduce the numbers offline

From the repository root, using the [pinned packages](../../../../ml_system/requirements.txt).

```bash
H=6e2f22cfe5758da8e55f697f449bc6d52b8331f049056e7acd3b86eb65a78a5d
P=benchmarks/system/auto/roles
python -m rigorml auto meter "$P/registration.json" "$P/record.json" --expect "$H"
python -m benchmarks.system.auto.roles.review --expect "$H"
```

The first command needs only the Python standard library. The second checks program hashes and recomputes all six paired contrasts from the [prediction rows](predictions.csv). Neither runs the submitted code or contacts a model. After reviewing the scripts, Linux users with bubblewrap and a dedicated venv on standalone CPython 3.12 can add `--refit-reviewed` to the second command to rerun the 18 program evaluations. The [worker](runner.py) expects a merged `/usr/lib` layout and fails closed if the sandbox cannot be started. Use `python -m benchmarks.system.auto.roles.stress --expect "$H" --refit-reviewed` for the separate sensitivity checks.

## Audit another experiment

Start with the [registration](registration.json) and use `ml_system.auto.meter.digest(plan)` to retain the SHA-256 of sorted, compact, UTF-8 JSON **before** the trial. Use a digest of the common data summary as `profile`. The [example record](record.json) has one list of chronological calls per arm. Each call has a hashed session ID, hashed prompt, model, effort, measured elapsed time, cumulative counters for that thread, and the digest of the evaluated source. The evaluator reports CPU and elapsed seconds and a score or failure per task. Log failed attempts too. Only the last round is for the audit.

The meter counts each thread's cumulative input and output once. Cache hits are part of input, reasoning is part of output. For other clients that report per-turn counts, accumulate within thread first. A missing final, failed turn, breached cap or incomplete experiment returns a nonzero status. Malformed records, cross-arm reuse and changed source hashes are rejected. The meter checks consistency of submitted records. Store the returned receipt separately and verify provenance with your own trusted event collector.
