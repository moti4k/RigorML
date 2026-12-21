# Resume a long Python experiment

[Short unattended jobs](UNATTENDED.md) · [Choosing a training scale](FIDELITY.md) · [Русский](CHECKPOINTS.ru.md)

Use [stages](ml_system/auto/stages.py) with a trusted Python solver on a local Linux or macOS filesystem supporting hard links, advisory locks and directory sync. Keep the existing task, model and evaluator. Make each expensive unit restartable, for example a data shard, a validation fold or eight trees in an ensemble. Give an independent method enough training before comparing it. Use [the rolling example](examples/research/rolling_quotes.py) for a complete application.

[Try an interrupted GRU](benchmarks/system/auto/decisions/FOLLOWUP.md) to verify training state, including the optimizer, sampler and hidden state in the middle of a sequence.

## Save a receipt before starting

Choose a deadline including validation and delivery. Pin inputs, split, code, environment, methods and metric in the design. Keep the returned digest outside the run folder. The deadline starts at initialization, even if no worker is active.

```python
from pathlib import Path
from ml_system.auto import stages

root = Path(".rigorml-runs/project")
design = {"dataset": "example-v1", "split": "by group", "metric": "loss"}
receipt = stages.initialize(root, design=design, seconds=3600, reserve=600)
print(receipt)
```

Run the following block with the same design and receipt after an interruption. This small example demonstrates the interface with placeholder bytes. Substitute fresh, deterministic callbacks returning a JSON result and optionally bytes. After a successful call, the same step ID returns the saved result. Never reuse an ID for changed work.

```python
with stages.writer(root, receipt, design=design) as job:
    job.step("control", lambda: ({"loss": 0.4}, b"checkpoint"))
    print(job.head)
    job.step("frozen", lambda: ({"choice": "control"}, None), phase="delivery")
    job.step("grade", lambda: ({"verified": True}, None), phase="audit")
    print(job.report())
```

Keep the printed event receipt separately. Pass it as `prefix=` to the writer to detect rollback behind the retained event. The read-only command verifies the chain, retained prefix and artifacts without loading models. Replace the two shell variables with the digests above.

```bash
python -m rigorml auto checkpoints .rigorml-runs/project \
  --expect "$INITIAL" --prefix "$EARLIER_HEAD"
```

A pending event alone gives no liveness guarantee. Check the original process handle before resuming. A second cooperating writer is refused. The next owner closes an interrupted attempt once. That interval includes downtime, so it is an upper bound on active training. Completed steps retain their original costs. Uncommitted work can run again. Callbacks must tolerate this and must never perform irreversible actions. Integrity requires independently held receipts and a trusted working directory. Checkpoints do not sandbox a solver or authenticate an untrusted file.

Search stops admitting work inside the delivery reserve. Supply a conservative `estimate=` in seconds for large steps. Late returns are rejected. Set a process-level timeout for hard enforcement during a blocking fit. Use a supervisor that respects the original deadline and bounded retries. The writer does not start a daemon. Once delivery starts, search stays closed. An audit needs a completed delivery step, may only retry the same ID and closes the study on success. Use a separate evaluator with independent data access where blindness is required.

## Count recovered work once

For repeated reports from one or more local experiments, give the collector its own SQLite file outside every run directory. Keep it on one trusted local disk. A migrated experiment must report to the same collector with the original initial receipt. You can copy a snapshot back to that machine and run the command there.

```bash
python -m rigorml auto checkpoints .rigorml-runs/project \
  --expect "$INITIAL" --prefix "$EARLIER_HEAD" \
  --usage-ledger .rigorml-runs/usage.sqlite
```

Read `usage.total_completed` for the latest count per job. The counters are snapshots, so never add them across retries. A successful replay adds zero to `usage.new_completed`. Failures and interrupted attempts have their own time in `attempt_seconds`. An unfinished step appears under `pending` until recovery. The collector verifies artifacts and the previously recorded event chain, then records attempts and advances its receipt in one transaction. If a stale or divergent copy arrives, keep the ledger and locate the newer valid history. Creating another database starts another accounting history.

This covers local accounting only. The worker may repeat work interrupted before commit. API providers, orders and external writes require their own safeguards. In a separate Linux guest drill, two hard resets interrupted a regression fit and its delivery acknowledgement. Four stages were counted once each. The interrupted interval was recorded separately. The 101 restored predictions matched a continuous fit exactly.

## Try a rolling study

Provide 45 permitted daily `YYYYMMDD.parquet` files. Each contains one side of disjoint five-minute markets with epoch-aligned start seconds (`start`), local receipt milliseconds (`ts`), one `asset` per market, unit-scale bid and ask (`b`, `a`), corresponding sizes (`bs`, `az`) and cumulative five-level depths (`bd`, `ad`). Do not combine sides. Review [the feature code](examples/research/quote_flow.py) and the resource requirements before launching. The first command only initializes the job. The second runs the worker in the foreground.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
job=.rigorml-runs/quotes
pin=$(python -m examples.research.rolling_quotes "$DATA" "$job")
echo "$pin"
python -m examples.research.rolling_quotes "$DATA" "$job" --resume "$pin"
```

The solver ranks completed panels by equally weighted daily mean squared error over eight forward folds. It predicts one-second changes of the last retained midpoint in cents. Conflicting snapshots at one timestamp are excluded. Features assume the millisecond has closed. No subsequent update means a carried-forward quote. Feed outages can bias this label. Check the reported no-refresh counts. The last five available days are evaluated after selection. Windows count available days, so inspect gaps separately.

The comparison starts with static queue imbalance, history and changes in pressure. [Gould and Bonart](https://arxiv.org/abs/1512.03492) study the next move. [Cont, Kukanov and Stoikov](https://arxiv.org/pdf/1011.6402) relate order flow to contemporaneous changes. This example tests a transfer to future changes using observed snapshots, including a proposed interaction between persistent top and deeper pressure. It measures forecast error only. It cannot establish execution quality or profit.

Trees are built in reproducible blocks. Development saves block predictions and delivery saves trusted model bytes. Preserve model files privately. Only load artifacts you produced and trust. Inspect the chosen recipe, columns, versions and chronology before reuse. This example reserves four hours after up to 24 h 15 min of search. It can stop earlier. It checks free space before building each shard and model block. RAM and total storage depend on event density. Profile your own data first. Use a new directory when the data or code changes.

## Budget for a complete comparison

The rolling example now finishes the static control first. Each subsequent batch measures two matched dates per candidate and orders candidates by their mean error on those dates. Before starting another fold it estimates the time to finish all remaining folds of that candidate. It uses the slowest observed fold, the share of blocks still missing and an extra allowance equal to the observed range of fold times. A deferred branch is logged. Completed alternatives can advance without waiting for a deferred family. Only full eight-date panels enter selection.

This is a time estimate, not a statistical rejection. It assumes similar work per block. Data growth or contention can break that assumption. A first pilot can still run long. Keep a supervisor for hard deadlines. Use the original checkout to resume a prior study.

In a previous 24-hour run, two unfinished forest variants consumed 95.6% of the time spent in successful steps. At the final random forest fold the old schedule ran out of search time. Reordering the recorded durations left about 17,802 search seconds at the start of that fold, against an estimate of 10,679 seconds for the remaining work on that branch. The replay stops there because the original run has no completed score for that fold. This is a scheduling simulation. It does not show that the forest would have won.

## Check what survives a lost connection

A saved stage can resume once a worker starts again. Test process lifetime separately. In a short Linux drill, both a plain `nohup` launch and a new session via `setsid` lost the worker after SSH disconnected. Reopening the original run recovered the interrupted step and reused the completed baseline. A transient user service on that host survived the same disconnect. Each trial handled a deliberate GPU allocation refusal under a small per-process limit and verified the fallback calculation. No host memory exhaustion or reboot was involved.

On a host with a running user manager, first try a harmless short job in a new private run directory. For example, on the host run the following and reconnect after 20 seconds to check the file. The temporary service exits on its own.

```sh
probe=$(mktemp -d)
printf '%s\n' "$probe"
systemd-run --user --collect --working-directory="$probe" /bin/sh -c 'sleep 15 && echo complete > result'
```

A user manager can itself stop after logout. Check the actual host, scheduler policy, environment and GPU access before relying on this method. Keep the saved receipt outside the working directory. Reopen using the original deadline and design. A surviving worker must keep ownership of its writer lock.

In `run.report()`, wall time splits into completed, failed and interrupted attempts, a pending interval and time outside attempts. Interruptions include downtime until recovery. Search overrun overlaps those intervals and should never be added again. Failure counts are grouped by exception class. A closed report freezes the remaining slack at closure. For a reproducible local drill, run `python -m benchmarks.system.auto.decisions.recovery`. Its child process really exits while its 7- and 30-day clocks are simulated.

## Forecast before observing the outcome

[ForwardBook](examples/research/forward_variance.py) is a small offline example of a different restart problem. Each forecast must exist before its target window begins. You can reconstruct a missed label later. You cannot reconstruct a missed live decision. Bring your own UTC minute bars in [spot kline format](https://github.com/binance/binance-spot-api-docs/blob/master/rest-api.md#klinecandlestick-data), starting with 720 consecutive completed minutes. Use the same asset throughout. The example contains no network or order code.

```python
from examples.research import forward_variance as fv

# first_ms is an exact UTC five-minute boundary. Use Unix milliseconds throughout.
book = fv.ForwardBook(first_ms, count=2016)
for slot, (row, issued_ms) in enumerate(durable_history):
    book.commit(row, issued_ms)

cutoff = book.cutoff
bars = fv.parse(snapshot, cutoff)
row = book.prepare(bars, received_ms)
# Persist row and the original snapshot. A successful stages.step records completion time.
job.step(f"forecast-{cutoff}", lambda: (row, snapshot_bytes))
event = job.completed[f"forecast-{cutoff}"]
book.commit(event["value"], int(1000 * event["time"]))
print(book.summary())
```

On recovery rebuild `durable_history` from the completed events in their original order. Check that the input window ends exactly at the next cutoff. Record a missed slot with `{"origin": cutoff, "error": "missing"}` and its actual timestamp. Never train on data received after a decision. A decision at or after cutoff plus one minute misses the window. Supply two further snapshots after the last scheduled forecast to collect its labels. Check paired coverage alongside the mean loss. Log the completion clock, data arrival clock, process costs and calendar duration separately.

The target sums five squared minute log returns in basis points, starting one minute after cutoff. The [multi-scale linear model](https://academic.oup.com/jfec/article-abstract/7/2/174/856522) motivates the 5, 30 and 120 minute lookbacks in this example. The comparison uses `log(v) + y/v` for positive forecasts v and observed variation y. Lower is better. See [Patton on proxy outcomes](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf). This proxy and these experiments do not establish trading profitability.

[Precision mixing](ml_system/auto/precision_mix.py) combines two inverse variances. With `p = (1-w)/a + w/b`, each loss is `y*p - log(p)`, convex in w. The solver minimizes the sum plus `3*(w-0.5)^2` by checking the endpoints and bisecting the derivative. The last 72 resolved predictions by issue time are eligible. The fixed harmonic mixture isolates the effect of adaptation. A separate arithmetic ensemble tests whether simpler averaging generalizes better. Keep the uncorrected ridge visible to detect failures at the positivity floor.
