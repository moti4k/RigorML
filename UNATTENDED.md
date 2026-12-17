# Leave one experiment running

[Русский](UNATTENDED.ru.md) · [Task cards](AUTO.md) · [Free-form work](OPEN.md) · [Checkpoints for longer experiments](CHECKPOINTS.md)

Use this command on **Linux or macOS** for a supported task with a local dataset, a trusted checkout and the [core environment](README.md#run-a-real-experiment). It can run after you close the terminal. The computer must remain awake. No ongoing chat, subscription, GPU or scheduler is required.

## Try it

Run from the checkout. Use a new directory for the study.

```bash
python examples/research/digits.py .rigorml-runs/images.csv
job=.rigorml-runs/digit-study
python -m rigorml auto unattended start "$job" .rigorml-runs/images.csv \
  examples/research/digits.json --wall-seconds 600 --background
python -m rigorml auto unattended status "$job"
```

Save the printed request hash separately. Without `--background`, the command waits and returns the status. When `status` is `complete`, open the file in `report` relative to the job directory. It links to development contrasts, source records, the held evaluation and the exact replay card. The last command in the report reruns verification against the original data. Keep the final receipt separately too. A PID confirms launch only.

### Watch in Codex

Ask *Show this run in Studio beside our chat.* From the checkout, install `python -m pip install -r ml_system/studio/requirements.txt` in the same environment. Run `python -m rigorml studio serve --study "$job" --port 0` and open the printed local URL. **My study** follows this run across restarts. [Read the charts and verify the recipe](STUDIO.md#follow-your-own-study).

### What the supervisor decides

1. **Check the request.** Bind the original data, card, relevant code and package versions. The request and logs contain private paths. Keep this directory private.
2. **Preserve a working solution.** For table, forecast, image, waveform, text and ranking tasks, fit the strong starter portfolio before retrieval. Keep its prediction signature, score, recipe and backup. A user-specified starter stays in the portfolio.
3. **Review the task.** Use the local catalogue and the fit diagnostics, including residual concentration, shape and fold scores. Source records are leads for testing. The web option below adds metadata. Neither online results nor downloaded code control execution.
4. **Try to improve.** Adaptive search tests changes derived from fit errors, study templates and other representations. It allocates repeat trials by development gain, cost and novelty. With enough time and slots, `auto` tries an inner-fold ensemble. With fewer slots it can still try one if no starter wins across all inner folds. These are scheduling heuristics. Override with `--effort card`, `fast` or `quality` where [supported](AUTO.md#choose-the-search-depth).
5. **Lock one decision.** A challenger must pass the task's guard, match the baseline starter and its check predictions, and improve the development metric in its correct direction. The supervisor keeps the control on ties, mismatches and failed optional searches. Check how many proposals actually ran. A short budget can leave zero. The frozen decision is in `decision.json`.
6. **Deliver.** Verify only that decision in a separate directory. A failed verification can retry the same choice. It cannot trigger model reselection. The selected model, its internal controls and exploratory contrasts may appear in the report. Treat previously inspected held rows as development data for future work.

**Market cards** use one historical evaluation with six contrasts and an abstention control. When eligible, the automatic mode combines multiple training histories. The evaluator preserves the declared clocks, fee stress and minimum activity requirements. No orders are placed.

## Resource and network boundaries

- The required wall limit counts from request creation, including downtime, discovery, retries and audit. By default 30% is held for audit. Override it with `--reserve`. Both fitting stages also share the card's `seconds` limit. Time spent in killed attempts counts. Startup validation, filesystem checks and cleanup can add overhead. Each stage runs alone with native thread hints set to one. The supervisor does not enforce a machine-wide CPU, disk or RAM quota.
- The trial cap applies to proposals in one adaptive search. It excludes starter fits, repeated interrupted work and refits. This is a finite job. It can finish early. It does not keep searching until the deadline.
- Default operation stays offline. To collect public leads, append `--public-topic "handwritten digit classification"` at start. Only supply words you may disclose to Crossref and GitHub. Each service can return up to five records. A service failure is recorded. No dataset, private goal or file path is appended to the request. The supervisor does not read whole papers, execute repositories, buy data, submit entries or call a hosted model.

## Stop, diagnose or resume

```bash
python -m rigorml auto unattended stop "$job"
python -m rigorml auto unattended status "$job"
# Once active is false, with time remaining
python -m rigorml auto unattended resume "$job" --background
```

Stop requests interrupt the current stage. Wait for the lock to clear. Completed stages are reused. The interrupted stage starts over in a fresh directory. After an unexpected signal the supervisor retries that stage automatically once within budget. A lost supervisor or a machine restart needs `resume`. There is no boot service. The original deadline never moves.

Review `status.json` for charges, failed attempts, skipped steps and timestamps. Each numbered folder contains `worker.log`. Detached jobs also have `supervisor.log`. Missing controls, exhausted audit time and inconsistent artifacts are failures. Restore the exact input or checkout before resuming. Never edit receipts to force a resume. A trusted local directory is required. File hashes detect accidental changes and cannot defend against a writer who replaces the whole study.

[Run the offline contract tests](benchmarks/system/tests/test_unattended.py) with `python -m unittest benchmarks.system.tests.test_unattended`.

## Long studies

Tell the agent the actual deadline, the compute you can spend, the metric and what you need delivered. For example, “I have a week, one GPU for 36 hours, no paid data. Minimize validation log loss. Deliver a reproducible CPU model by Friday at 18:00 UTC.” Let the agent derive the remaining window from the earlier deadline and [allocate work](ALLOCATION.md). For task-specific GPU training, use the project's own training loop and checkpoints. The unattended starter runs CPU jobs.

**Check the two clocks.** `--wall 3d`, `--wall 1w` and `--wall 30d` mean elapsed days of 24 hours. An exact calendar deadline can be expressed in remaining seconds. The task card's `seconds` limits combined fitting time. A demo card with 300 seconds still stops after at most five minutes of supervised fitting. Choose the audit reserve from observed replay and delivery costs with `--reserve 12h`. Status includes the binding limit, time remaining for fitting and the reason a search stopped. Keep an additional margin for packaging outside the job.

**Change the hypothesis while the final score stays closed.** With `--hold` the job returns in `review`. Resume preserves that choice. Use `finish` to open the audit. For a supervised problem, reserve part of the proposal count and fitting time for a custom method at launch. This implies a hold. For example, a card with 14 trials, 129600 fit seconds and these settings leaves 12 built-in trials and protects two original trials and 8 fit hours.

```bash
python -m rigorml auto unattended start "$job" "$data" "$card" \
  --wall 1w --reserve 12h --native-trials 2 --native-time 8h
python -m rigorml auto unattended status "$job"
# The solver trains using only the exchange. Send all challengers in one batch.
python -m rigorml auto unattended finish "$job" \
  --entry first method.py first.csv --entry second alternative.py second.csv
```

Use the relative `exchange` directory in status. Give the trainer only `fit.csv`, `query.csv` and `schema.json`. Recreate the split discipline inside fit. Do not fit on the query or infer split membership from row order. Follow the [prediction format](OPEN.md) and preserve token alignment. Keep source and forecast files unchanged. The evaluator hashes external code and replays forecasts without executing that code. Train and verify deployment separately. The exchange is a data boundary in a trusted directory. Use an isolated worker for untrusted code.

The review clock starts as soon as the job reaches review, including time spent waiting. Original trials can also use spare fitting time. The evaluator rejects late entries. Limit resource use by the external trainer separately. To keep the incumbent, run `finish "$job"` without entries before the audit reserve starts. After a batch is pinned, retry only that batch with `finish "$job"`. No process wakes the agent to finish a hold. Omit holds and original entries for a fully detached run. Market cards keep their cost-aware grader.

[Worked study](benchmarks/system/auto/long_search/README.md) with a failed proposal and a successful change of approach.

## Windows preview

For an experimental Windows run, open PowerShell in a fresh checkout with Python 3.12 installed. Use a private, local, writable directory. Run each line after the previous command succeeds. You can use the checkout directly without creating skill symlinks.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r ml_system/requirements.txt -r ml_system/studio/requirements.txt
& $py -m rigorml doctor
& $py examples/research/digits.py .rigorml-runs/images.csv
$job = ".rigorml-runs/digit-study"
& $py -m rigorml auto unattended start $job .rigorml-runs/images.csv examples/research/digits.json --wall-seconds 600 --background
& $py -m rigorml auto unattended status $job
& $py -m rigorml studio serve --study $job --port 0
```

Use `stop` or `resume` in place of `status` with the same job. A resume keeps the original deadline. Preserve the exact checkout for any ongoing study. The supervisor gives each training stage its own [Windows Job object](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects). If the host prevents assignment, the stage must stop before fitting. Inspect the supervisor log and use a supported host. Local CPU studies are the scope of this preview. The separate `auto launch` command still requires POSIX process groups.

The worker and replay tests have run under Wine on Linux using Windows Python. A native Windows run of the [manual workflow](.github/workflows/studio-windows.yml) is still outstanding.
