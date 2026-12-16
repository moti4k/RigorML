# Leave one experiment running

[Русский](UNATTENDED.ru.md) · [Task cards](AUTO.md) · [Free-form work](OPEN.md)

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

- The required wall limit counts from request creation, including downtime, discovery, retries and audit. Search stops at 70% of this interval. Both fitting stages also share the card's `seconds` limit. Time spent in killed attempts counts. Startup validation, filesystem checks and cleanup can add overhead. Each stage runs alone with native thread hints set to one. The supervisor does not enforce a machine-wide CPU, disk or RAM quota.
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
