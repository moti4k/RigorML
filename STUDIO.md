# RigorML Studio

[Quickstart](README.md) · [На русском](README.ru.md) · [Evidence and limitations](benchmarks/system/studio/README.md)

Studio follows local training runs and helps decide when a new one fits. Use it from a trusted checkout on a single-user machine. Start with Python 3.12 and the [core environment](README.md#run-a-real-experiment).

```bash
python -m pip install -r ml_system/studio/requirements.txt
python -m rigorml studio demo
python -m rigorml studio serve --work
```

Open `http://127.0.0.1:8765/`. The dashboard starts a small synthetic manufacturing example when resources allow. Use **RU** or **EN** to change the interface. Stop with Ctrl+C. To just look, run `python -m rigorml studio`. Starting a read-only viewer leaves the queue alone. A separate `python -m rigorml studio worker` can run without a browser. Use `worker --once` for a single admission attempt. Exit code 2 means no eligible job.

## Project sessions

The [Codex runner](.codex/INSTALL.md#show-the-live-result-in-codex) connects work commands automatically. Direct invocations of `rigorml.py` do the same when `CODEX_THREAD_ID` is present or `RIGORML_STUDIO=auto` is set. Outside Codex opt in with that variable or use the manual queue above. Set `RIGORML_STUDIO=off` for scripts that must avoid automatic startup. Explicit `session` commands still work.

From a project with an installed link, run any of the following via the agent or directly with Python 3.12.

```bash
python3.12 .agents/skills/using-rigorml/run.py session open --lang en
python3.12 .agents/skills/using-rigorml/run.py session status
python3.12 .agents/skills/using-rigorml/run.py session note eda "Checked duplicate IDs" --next "Validate split boundaries"
python3.12 .agents/skills/using-rigorml/run.py session close
```

- **Overview** shows the last updates, attached study or plan and available resources. **Reports** shows up to 80 recent updates and the original receipts when supplied. A launched background process still needs its own evaluation. See **Study** for the current stage, attempts, selection and final audit.
- **Automatic updates** include command outcomes and selected aggregates from EDA, investigation, research, graph review, probes and paired comparisons. Tracked plans, saved continuation reviews, unattended studies and queue jobs attach as they run. The viewer reads the latest attachment of each type. Restore an existing project with `session open --plan DIR --study DIR --review FILE --review-receipt SHA256`. Omit unused pairs. Keep the receipt from the original review. Changed history is hidden.
- **Native work** appears when the agent [records a milestone](skills/using-rigorml/studio.md). The viewer does not read the conversation or intercept arbitrary scripts. A command event records the last observed status. An abruptly killed client may leave an unfinished entry. Consult the study or queue for live process state.
- **Privacy** · Use on a trusted single-user host. The server binds to loopback with read-only HTTP access. Other local clients could read the dashboard. The history, attachment locations and default project queue stay under `~/.rigorml/sessions/`, keyed by resolved working directory and optional `RIGORML_TASK`. Use a distinct task key to isolate studies in the same folder. Explicit `studio --home` selects that private queue. Keep keys stable across commands. No input rows, command lines or chat content are copied to the timeline by the runner. Labels, notes and plan text can be visible, so keep them non-sensitive.
- **Lifetime** · The viewer stops after an idle hour without reads or updates. Closing it leaves training and records intact. Reconnect with the next work command or `session open`. The address can change on restart. A remote loopback URL requires access on that host or a permitted tunnel. For full host telemetry and the queue, install the Studio requirements and restart the viewer.

## Read a decision

Open **Reports** after an unattended study. The first score describes the data used to choose the method. Compare the next two scores on the same held rows. A positive absolute gain favors the frozen choice, including for losses where lower is better. If both forecasts and scores match, Studio identifies the unchanged baseline. An interval crossing zero gives inconclusive evidence. The interval describes the paired evaluation under the study's resampling assumptions. It cannot certify transfer to other populations or times.

An agent can read the same fields as JSON without a browser. Keep the original request digest at launch. On later visits compare the report digest against a separately retained copy as well.

```bash
python -m rigorml session result --study RUN --expect-request REQUEST_SHA256
python -m rigorml session result --study RUN --expect-request REQUEST_SHA256 --expect-report REPORT_SHA256
```

Omit `--study` to read the project attachment. Before completion only the status, request digest and next stage are available. The final record includes the original decision and report digests, selected model, comparator, metric direction, development and held measurements, absolute gain and paired interval where available. A digest check establishes file consistency. Reproduce the predictions separately using the study's instructions. For market simulation inspect missing outcomes, fees and delays. A positive historical scenario alone provides no evidence of live fills.

## Follow scheduled predictions

For delayed labels or a live evaluation, let the producer atomically replace a small local JSON file after recording each batch. Use the original schedule and threshold agreed before evaluation. Set `at` to the snapshot time in UTC milliseconds. For example, after 40 of 100 opportunities, two predictions were missed, three await labels and 35 have been scored.

```json
{"at": 1767225600000, "summary": {"planned": 100, "slots": 40, "forecasts": 38, "paired": 35, "missed": {"timeout": 2}, "unresolved": 3}}
```

```bash
python -m rigorml session coverage progress.json --label "Five-minute forecasts" --planned 100 --minimum 0.95 --stale-minutes 15
python -m rigorml session coverage --clear
```

The second command detaches the file and preserves the study. Only counts, the timestamp and the supplied public label reach the page. Limit the file to 64 KiB. Keep it private. The viewer rereads this local file. It cannot fetch new data from an external producer or certify the provenance of the counts. Stale snapshots are marked. For a remote study use an authorized local copy and preserve its original timestamp.

- `slots` counts elapsed prediction opportunities. Final reads to settle labels beyond `planned` add no extra opportunities. Use a single shared eligibility schedule for paired methods.
- `forecasts` counts timely predictions. `paired` counts those with a usable outcome. Optional `unresolved` includes every issued forecast without a pair. Optional `expired` is the subset that can no longer resolve. Optional `missed` counts unissued opportunities by reason.
- Required pairs equal the ceiling of the planned count times the minimum fraction. The most optimistic final count includes every pending label and every future opportunity. An impossible threshold stays visible even if the remaining model scores are excellent. The pace warning compares the share already lost among elapsed opportunities with the allowed share for the entire schedule. It is descriptive.
- A coverage threshold concerns data availability only. Check actual losses on common observations and assess whether gaps cluster. Never reconstruct a missed decision after observing its outcome.

## Read the workspace

Use the top navigation or the menu on narrow screens. Select **Live** to open the 16-job recording and **Recorded** to return to your queue. For a direct link, append `/?lang=en&demo` to the server address. The recording cannot change local jobs.

- With a trainer attached, **Overview** shows a run and the queue. Move the vertical guide across the chart to read exact values in the legend. Click to pin a step, use the arrow keys to advance and press Escape to return to the default step. Markers follow measured values. A dash indicates a missing measurement.
- With a plan alone, **Overview** shows a ring and the proposed next check. The inner arc measures the fraction passed. Each spoke represents one check. Its extension uses a logarithmic scale for attempts. Choose a spoke with the pointer or arrow keys and open its title for dependencies and status.
- **Reports** groups completed runs, failed or interrupted work, passed checks, unfinished areas and recent events. Expand an area and select a check to inspect it in the plan. **Print / PDF** opens the browser print dialog. Open `/?lang=ru#reports` for the local report in Russian.
- The appearance control switches between light and dark. Disable motion in the footer or in the operating system. The raised panels have a static fallback when WebGL 2 is unavailable.

Build an offline copy of the current interface with `python -m benchmarks.system.studio.preview --index studio.html`. The file embeds the public recording and the methods index. It excludes local jobs and private plans.

## Inspect a run in Relief

Choose **Focus view** in the footer. Open `/relief?lang=en&demo` for the recorded example or `/relief?lang=ru#plan` for a local project started with `--plan`. **Recorded session** and **Live** switch data sources. **Full Studio** returns to the complete toolset. Relief is a read-only viewer. Live data refreshes every five seconds while the page is visible.

- **Overview** groups project checks by area and puts unfinished areas first. Pick a bar to see checks and dependencies. **Events** opens the most recent entries from the tracker. The proposed next check can be waiting for resources.
- **Experiments** shows the name and status of the plotted run. The counters and queue cover the session. Move the guide across the chart, click to pin a step, use the arrow keys to advance and press Escape to reset. The legend follows the selected step. **Compare steps** shows the selected, best and final observations side by side. Unknown metric directions have no best step. In the example, validation log loss increases from 0.403703 at step 42 to 0.406226 at step 64 as training loss keeps falling.
- **Reports** lists completed jobs. With an attached plan and an empty job list it shows the passed checks and ranks areas by the count of outstanding checks. Each bar is scaled to the largest count. Select a row for its open items. **Print / PDF** uses the browser print dialog.

Only the navigation selector simulates glass. The chart and project ring stay matte. The labels and comparison table use original measurements. The panel transitions use WebGL 2 when available and fall back to static shading. Reduced motion follows the operating system. Appearance and language preferences stay in the browser.

For a portable recording, run `python -m benchmarks.system.studio.preview --relief studio.html`. The file embeds the public example, including a simulated plan. It does not include your private project or connect to a worker.

## Follow your own study

In Codex, ask *Open the current unattended study in Studio in the side panel. Show the selected model, its baseline and any failed attempts.* You can also start the viewer directly. Use the folder containing `request.json` and `status.json` from [the unattended example](UNATTENDED.md).

```bash
job=.rigorml-runs/digit-study
python -m rigorml studio serve --study "$job" --port 0
```

Open the loopback URL printed by the server. **Open study** shows each attempt, what the model search tried and skipped, the selected and backup recipes, data checks, sources, agent records and report hashes. The viewer can stay open during training. The next stage is an estimate. Timeouts, optional stages and recovery can change the order. The development curve shows the incumbent inside the search, which can differ from the final choice. The headline switches to the held score only after verification. Positive gain means improvement in the metric's preferred direction. Historical simulations show coverage and may select no action.

- **Scope** · The attached run has its own supervisor. The Studio queue, pause button, host counters and process table have separate scopes. Use [stop and resume](UNATTENDED.md) for the attached run. Studio never starts a trainer on a browser request.
- **Privacy** · Keep Studio on your own machine. Model identifiers, method names, aggregate diagnostics and digests are visible. Input paths, raw rows, prompts and task text stay out of the study view by default. To show the task goal and original fit cap, add `--study-card examples/research/digits.json` with the exact original card. Each metadata file is limited to 4 MiB. A changed receipt or missing required file hides the result. These checks detect inconsistency. Keep your original receipt separately to verify provenance.
- **Agents** · Optionally add `--panel path/to/nominations.json` from a local Arena run or `--panel benchmarks/system/arena16/confirm/agents.json` for archived examples. Roles, proposals, token counts and elapsed times come from those separate records. Their costs are never attributed to the attached run. Local supervisor stages use no agent tokens.

### Prior experiments

Ask Codex to [review the existing project](CONTINUE.md#show-the-history-in-studio). Supply the original snapshot and the SHA256 kept separately at creation with `--review FILE --review-receipt DIGEST`. These options work with or without `--study`. Open **Inspect history**. The viewer reads a regular file up to 16 MiB and checks its hash on each refresh. It hides changed or inconsistent comparisons. The hash identifies the reviewed bytes. It cannot certify the original experiments.

If a [split audit](CONTINUE.md#check-the-training-boundary) finds overlap or late labels, the panel shows counts and withholds the affected comparison. Rebuild both arms under a new split ID.

The history panel shows up to 50 development comparisons, failed runs, missing pairs and code or log warnings. Means give each matched seed and fold equal weight. Positive gain always means better. Check the task's pooled score separately. A falling fold can deserve attention even when average accuracy improves. Use the private [regression pointers](CONTINUE.md#find-a-regression) to investigate.

The review sends counts, aggregate scores, known metric labels and a digest to the browser. Paths, source excerpts, observations and individual predictions stay local to the report. Enable `--review-names` only if method IDs can be displayed. Other panels retain their own visibility settings.

### Measure the exported recipe

For a completed supervised job, take the frozen decision receipt from your independent record. Run in another terminal with the original input. Replace `RECEIPT` below.

```bash
python -m rigorml studio measure .rigorml-runs/digit-study .rigorml-runs/images.csv --expect RECEIPT
```

The command refits the recipe, compares its predictions with the stored held batch and writes `studio-profile.json` inside the job directory. **Models** shows one batch time including refit and preprocessing. File loading and online serving latency are outside this measurement. **Data** shows missingness and the target distribution on the search split only. The profile is optional. Move it out of the directory to withdraw it or repeat the command to refresh it. The browser reads small summaries and digests. Use the verification command from the report to recheck the full bundle.

![Earlier Studio interface showing a recorded session with a validation curve, host telemetry and the run queue](benchmarks/system/studio/desktop.png)

For an offline tour without Python, download the [Studio 1.8 example](https://github.com/moti4k/RigorML/releases/download/v1.8.0/RigorML-Studio.html). The HTML contains a sanitized snapshot of 16 jobs, sampled host counters, four studies and a searchable index. It works offline. Opening an external citation uses the network. The current interface opens this sample from **Live** in the top bar. Select **Recorded** to restore the local queue. A recording never controls jobs.

**Try this in the recording.** On Overview the training curve keeps improving after step 42 while the lowest validation loss has already been reached. Use the arrow keys on the chart to inspect individual steps. The chart comes from the staged predictions of a finished fit. The active job appears separately above the chart. Select **Defects · adaptive** under the chart, open **Details**, then **Compare matched runs**.

## Where to look

| Question | View |
| --- | --- |
| What is running? | **Overview** shows active jobs, machine pressure, a selected run and queued work. The chart identifies the job and its status. It can show a completed run while another is starting. |
| Where did time and RAM go? | **Runs** filters by status and searches names, IDs, metrics, policies and selected models. Select a row for a memory trace and step or trial measurements. Download the filtered rows as CSV. |
| What starts next? | **Queue** shows priority, eligibility, wait estimates, missing resources and an execution timeline. With `serve --work`, promote, hold or release a queued Arena run. |
| Which result is better? | **Compare** lists completed Arena audits in matched groups and plots the trade-off between score and wall time. Open a row for its control, uncertainty and slices. |
| Which process owns the memory? | **Resources** lists live local PIDs belonging to registered trainers. Machine totals cover all programs. The host switch changes resource telemetry only. |
| Where should I resume? | **Project plan** shows the next experiment, checks, versions, recorded costs and dependencies. |
| What can I try? | **Methods** shows implementation details, controls, rejection criteria and sources. **Next checks** in run details links to relevant tests based on development folds, metric, split and trial stability. It never schedules a job. |
| What changed in my project? | **Reports** links results to runs and checks, with remaining work grouped by area. |
| What has already been measured? | **Studies** contains the [published experiments](benchmarks/system/studio/README.md), separate from this machine’s results. |

The browser shows up to 100 jobs with active jobs first, then waiting jobs, then recent history. Counts cover the entire queue. Filters, charts, comparisons, schedule projections and CSV exports cover the displayed set. The underlying per-job files remain in the private home.

### Resume a project

Use the [versioned tracker](PROGRESS.md) and start `python -m rigorml studio serve --plan PLAN_DIRECTORY`. Open **Project plan** for the suggested experiment, checks by area, prerequisites, recheck status, recorded minutes and recent trials. The example uses simulated plan events. Live attachment is optional and read-only, even with queue controls enabled. The last tracker command writes `overview.json`. Its timestamp identifies that snapshot. Run `auto track next` to recheck evidence. Studio reads this summary only and never follows evidence paths. Check titles, IDs, areas and next-test text are visible on this computer. Keep secrets out of those fields. Raw notes, run versions, the private goal and evidence files stay outside this view.

### Reading a comparison

Only runs with matching dataset fingerprint, evaluation contract (including split and seed), domain, role layout and evaluator implementation with library versions share a group. A custom trainer’s self-reported score stays out. The original Arena receipt must match the decision file. Use [Arena](benchmarks/system/ARENA.md) to verify or replay a decision. A matching group does not guarantee identical compute budgets or machines.

**Gain** is improvement over that run’s own starter in metric units. Positive always favors the selected model. The paired 95% interval compares against the starter. It does not test the gap between the top two runs. A frontier point has no other displayed run at least as good and fast with a strict advantage in one dimension. Ordering observed results is descriptive. Protect a fresh evaluation set if the audit informs another change.

### Resource sampling

CPU, available RAM, swap and free space come from [psutil](https://psutil.readthedocs.io/en/latest/). The disk is the **queue volume**. External datasets or scratch volumes need their own checks. Rates use consecutive host samples. NVIDIA utilization, memory, temperature and power use [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/) where available. Apple Silicon shares system memory. A dash means no reading. The sparklines show recent changes on independent scales. The default sampling intervals are 3 seconds locally, 20 seconds over SSH and 0.5 seconds per supervised process tree. Brief peaks and exited children can be missed. Summed RSS can double count shared pages. Each new job stores up to 120 RSS peaks. The window starts at one second and doubles as needed, retaining the time and size of each peak. Old runs with only a maximum keep that single measurement.

On Linux, Studio also reads available [hardware monitor channels](https://docs.kernel.org/hwmon/sysfs-interface.html) without elevated privileges. It shows the maximum available reading per CPU sensor type across packages. [AMD Tctl](https://docs.kernel.org/hwmon/k10temp.html) is a cooling control value that may differ from die temperature. CPU package watts require a recognized, explicitly labeled power input. They exclude the rest of the system. Unsupported channels are omitted. On a Linux peer without psutil, Studio can still use the kernel CPU and network counters.

Select an SSH host under **Resources** to inspect the last successful probe. Sent and received bytes are the script and JSON sizes at the controller. Elapsed time includes SSH setup, remote sampling and response time. The network chart uses all interface counters, including virtual interfaces that may count the same traffic twice. Neither measurement estimates training bandwidth. On a successful `studio relay` or `studio route` call the CLI returns an `exchanges` list with the action, `sent_bytes`, `received_bytes` and `elapsed_ms` per message. These omit SSH framing, stderr and retries. They stay outside job identities and receipts.

### Project reports and custom limits

Use `--auto` to queue a [verified local project](AUTO.md). The worker writes `run/report.md` and `run/summary.json` in the private job directory. Keep the receipt printed in `output.log` separately. After a successful freeze, use `rigorml auto verify` with that run directory, the original input, the saved card and the receipt to recover the report. Leave the interrupted queue record intact.

```bash
python -m rigorml studio config --mode custom --threads 3 --ram 8 --slots 2 --busy 75 --reserve-gib 20
python -m rigorml studio enqueue train.csv card.json --auto --name "Batch study" --threads 1 --ram 2
python -m rigorml studio serve --work
```

Custom mode allows up to four concurrent jobs. Absolute caps apply across reservations. The example admits at most two jobs with a combined three threads and eight GiB of declared RAM. It waits at 75% host CPU or above and keeps a 20 GiB disk reserve. Switch back with `python -m rigorml studio config --mode background --reserve-gib 2`. Increasing concurrency can raise actual peak memory.

**Resources** shows logical CPU readings on live hosts that provide them. **Runs** shows input bytes at registration and regular file sizes inside the managed job directory after completion. These measurements omit files elsewhere. The optional `--hourly-usd` flag on `enqueue` and `run` multiplies an explicit per-job rate by active wall hours. Leave it out for unknown pricing. Shared capacity, discounts and billing increments require a separate calculation.

For a depth card, inspect the locked rule, matched opportunities, missing histories, unresolved decisions and fee and latency stresses. Market results stay out of paired Arena comparisons. Open **Studies** for the [four-instrument check](benchmarks/system/auto/README.md#five-second-order-book-check). The [paired ETH study](benchmarks/system/auto/README.md#adding-trade-volume) shows how the conclusion changes under higher fees. The published v1.8.0 HTML contains the earlier four studies.

## Schedule local training

**Search depth** controls the experiments within a task. **Worker mode** controls shared capacity. For example, run a long Quality experiment in the background on a laptop, or several Fast experiments concurrently on a server.

```bash
python -m rigorml studio enqueue train.csv card.json --auto --name "Weekly demand" --threads 3 --ram 5 --hold
python -m rigorml studio serve --work
```

Open **Queue** and choose **Fast**, **Card** or **Quality**, then press **Release**. From a second terminal use `python -m rigorml studio queue quality JOB_ID` and `python -m rigorml studio queue release JOB_ID`. To skip the hold, enqueue with `--effort quality`. This changes neither the card's seconds nor its proposal cap. See the [allocation table](AUTO.md#choose-the-search-depth) for the minimum number of trials. Modes are locked on active jobs, remote tickets and custom programs.

For Quality inner folds, Studio uses the smallest of three, requested threads, and one process per 1.25 GiB requested RAM, with a minimum of one. This is a conservative concurrency heuristic. Measure the actual memory high-water mark with your data. A change discards stale time estimates. History matching includes the effort profile. Model verification and ordinary branches run separately from the parallel folds.

### Set worker capacity

```bash
python -m rigorml studio config --mode balanced --reserve-gib 20
python -m rigorml studio enqueue train.csv card.json --name "Weekly demand" --ram 3 --scratch 1
python -m rigorml studio status
# Replace JOB_ID with an ID from status. These actions apply only before admission.
python -m rigorml studio queue first JOB_ID
python -m rigorml studio queue hold JOB_ID
python -m rigorml studio queue release JOB_ID
python -m rigorml studio pause
python -m rigorml studio resume
```

Use an [Arena task card](examples/arena/card.json) with an explicit metric. Job registration hashes the CSV and copies the card. Inputs are checked again at launch. Training uses the existing offline Arena runner. The optional `--library` adds research context. `--memory FILE` captures an immutable copy of a paired development ledger. Add `--experimental-transfer` only to test reordering under adaptive or uniform policies. Hold the number of fits and the split fixed and retain the result without transfer. See [the comparison](benchmarks/system/studio/README.md).

| Mode | CPU thread budget | RAM budget | Concurrent jobs | Hold new jobs above |
| --- | ---: | ---: | ---: | --- |
| background, default | 25% | 35% | 1 | 70% CPU |
| balanced | 60% | 65% | 2 | 85% CPU |
| maximum | 95% | 85% | 4 | No host CPU threshold |

The queue uses SQLite transactions to reserve capacity across workers sharing one home. It admits the highest-priority eligible Arena job, breaking ties by registration time. A large request can wait while a smaller job fits. A held job is unnumbered until release. Foreground scripts request admission independently. A change to a job already claimed by a worker is rejected.

The preview calls the same resource checks as the worker. Future times assume current machine conditions and known durations for active reservations. It stops projecting past an unknown or overdue finish. It omits start times when there is no recent worker heartbeat. New work, user actions and external load can move these estimates.

Pausing stops new admissions. Active fits continue. There is a minimum of one thread. The default disk reserve is 2 GiB plus requested scratch. Available RAM must cover the active reservations, the next request and 0.5 GiB spare. This can err on the conservative side. For an identical Arena input, policy, card, thread count and ledger within the last 100 successful jobs, the scheduler increases the request to at least 125% of the largest observed RSS and reports typical elapsed time. It never shrinks the declared memory.

Limits are **admission estimates**. BLAS and OpenMP thread counts are set in the child environment. Trainers may override them or allocate unexpected memory. The scheduler does not impose kernel memory quotas, kill other applications, delete caches or force arbitrary models to checkpoint. In a shared cluster, apply the site's scheduler limits too. Keep other job schedulers and CUDA device restrictions in mind. Each positive VRAM request needs a separate visible NVIDIA GPU below 15% utilization and enough free memory. CPU jobs hide CUDA. NVIDIA index and full UUID allowlists are respected. Set a single device by full UUID if the driver remaps device indices. No GPU work is scheduled on a read-only SSH peer.

## Follow your own trainer

Start the read-only viewer in one terminal. From the same checkout and environment, run [this CPU example](examples/studio/digits.py) in a second terminal. The bundled digit images require no download.

```bash
python -m rigorml studio run --name Digits --steps 48 -- python -m examples.studio.digits
```

Select **Digits** on Overview and switch between log loss and accuracy. Each epoch reports both training and validation log loss plus validation accuracy. Very fast machines may finish before the first refresh. The curves stay in Runs. The CSV puts the displayed validation value in separate trainer columns, leaving the Arena audit blank.

For a script using an NVIDIA GPU, specify the VRAM estimate and time to wait for capacity.

```bash
python -m rigorml studio run --name "Encoder" --threads 2 --ram 4 --vram 6 --steps 64 --wait 120 -- python train.py
```

Run trusted programs only. This command waits in the foreground for up to 120 seconds for admission, then runs the program with its normal local privileges. Commands are never posted from a browser or stored for later execution. Omit `--vram` for CPU. For charts, make the checkout importable and add the following inside a validation loop.

```python
from ml_system.studio.runtime import emit
emit(epoch, "log_loss", float(training_loss), stage="Train")
emit(epoch, "log_loss", float(validation_loss), stage="Validation")
```

Use one writer. `--steps` is the optional final step number. Studio reads the last 64 KiB of the metrics file, retaining up to 200 observations across stages and metrics. The latest value replaces a duplicate step within a series. Chart minima and maxima refer to this displayed history. Omit `--steps` if the final step is unknown. Custom metrics are self-reported. Arena publishes intermediate fold scores when proposals are ready, trial scores at the frozen decision and final scores after the audit. Very short runs may finish between two refreshes.

### Choose a batch for a custom trainer

Try the [digits example](examples/studio/batches.py) if you need to pick among several batch sizes. A quick fixed-size run may finish sooner than the probes. The [measured comparison](benchmarks/system/studio/BATCHES.md) shows when the largest batch lost quality.

```bash
python -m rigorml studio run --name "Batch study" --ram 1 --steps 24 -- python -m examples.studio.batches
```

Open the completed run and scroll to **Runtime** for the selected size, pilot time, expected fit duration and RSS with headroom, followed by the full training measurements. The private run folder keeps `batch-plan.json` with the candidate measurements and a snapshot of the choice before training. Each update replaces that file. The public view exposes only the selected size and numerical cost summary.

To adapt your own trusted CPU trainer, call `ml_system.studio.pilot.fit(prepare, [16, 64, 256], steps=24, seconds=90, ram_gib=1, goal="minimize")`. Return a fresh `step(epoch)` function from `prepare(batch, probing)`. Start from the same weights and sample order. Have each step process a comparable amount of work and return one scalar development metric. Avoid writing checkpoints or metrics in probe mode. The helper calls each probe for three steps by default, resets training state and returns the final step result and report.

- Use `minimize` for loss or `maximize` for a score. A positive `tolerance` allows a faster candidate within that absolute difference from the best feasible early metric. Use `speed` only if changes are acceptable or quality is controlled separately.
- Costs cover the pilot and training loop. Data loading outside the call and unrelated work are separate. A cold first step is measured once. Later timings estimate the remaining steps. Selection requires 20% extra forecast time and 20% RSS headroom. It stops probing larger batches if a sample loses memory headroom.
- The limit uses the smaller of the requested RAM and Studio reservation. In a standalone run pass `ram_gib` explicitly. The current process and observed descendants count toward RSS. Shared pages may be counted twice, and short peaks can be missed. GPU memory is outside this helper.
- Checks are cooperative. RAM is sampled between steps and about every 40 ms. A reached deadline or excess peak raises `pilot.BudgetExceeded` at a boundary. A long step can overrun before it returns. Use a checkpoint handler or an OS-level limit for stronger protection. No other processes are signaled. Existing uninstrumented programs keep the usual admission behavior.

### Single-GPU pilot

For PyTorch on one NVIDIA GPU, opt in with `cuda=True` in `pilot.fit` and request `--vram` from Studio. Install the relevant PyTorch build in your trainer environment. The following example uses scikit-learn and PyTorch. Replace the output path on each run.

```bash
python -m rigorml studio run --name "GPU validation" --ram 4 --vram 2 --threads 2 --steps 40 -- python -m examples.studio.gpu_digits .rigorml-runs/digits-gpu 181 minimize
```

Use `speed` for a matched throughput control. Studio writes the receipt to the private job log. The pilot synchronizes CUDA at step boundaries and tracks PyTorch's peak reserved memory. It applies a 20% margin for admission to the full fit. It stops between steps if a reservation is exceeded. Other GPU allocations, driver context and an allocation failure inside a step are outside this cooperative check. A GPU request does not convert CPU models to CUDA. See [measurements](benchmarks/system/auto/effort/README.md).

## Storage, recovery and remote access

The default state directory is `~/.rigorml/studio`. For a separate trusted workspace use `python -m rigorml studio --home /private/path serve --work` and repeat the same home in each terminal. Keep the directory private. Each ID has an output log and, for Arena, a run folder. Logs may contain anything printed by the training script. The UI omits logs, commands, CSV paths, raw rows and environment variables. Labels and metrics are visible. Never include secrets in them.

The queue survives a restart. A dead supervisor and missing training PID mark the job interrupted on the next active worker scan. If the decision was already frozen, use its saved digest and `lab arena grade` on the original CSV. If it was not frozen, enqueue a fresh run or supply a trainer's own checkpoint argument. Preserve the failed run for diagnosis.

```bash
python -m rigorml studio serve --peer my-linux-host
```

The opt-in probe sends the bundled [host sampler](ml_system/studio/probe.py) to `python3 -` over an existing SSH connection with strict host-key checking. It reads machine counters only, including a Linux fallback without psutil. It does not install software or submit jobs remotely. To supervise training on a second machine, run its own Studio there and forward the same loopback port using `ssh -N -L 8765:127.0.0.1:8765 my-linux-host` from your laptop. Use an unused port on both ends. Never expose the dashboard on a public interface. Loopback, same-origin checks and a per-session control token assume a trusted local user. They do not authenticate other local processes.

### Checkpointed training

The [recovery example](examples/studio/recover.py) trains a digit classifier with momentum. Install Studio dependencies first. Use a fresh private directory and retain the registration hash. The commands below pause after four epochs and resume from the fifth. The second command can also run under `studio run` like any trusted foreground trainer.

```bash
dir=$(mktemp -d)
job="$dir/classifier"
key=$(python -m examples.studio.recover register "$job")
python -m examples.studio.recover train "$job" "$key" 4
python -m examples.studio.recover train "$job" "$key"
```

For a stronger check, `python -m benchmarks.system.auto.recovery` runs a continuous fit and deliberately terminates its own second trainer during epoch five. It clears the derived feature cache, restores epoch four and compares optimizer state, random stream, weights, validation probabilities and the entire score history. On macOS and Linux, all 12 epochs matched the uninterrupted run on the same host. Reopening the completed job added no steps.

[Use the Python helper](ml_system/studio/recovery.py) for your own program. Register its code and input files, versions, configuration, step count and byte limits. Each callback receives the committed state, one-based index and a session. Return all state needed to reproduce the next step as bytes, plus a finite metric. Keep external effects outside the callback. A retry can repeat an unfinished step. Never deserialize untrusted model data.

Only the latest committed checkpoint is retained. The private SQLite database stores every committed score and limits state and derived payload bytes separately. Database overhead, journals, temporary allocations and unrelated files need additional room. Clearing this job's cache preserves its checkpoint. The time limit applies to each invocation and the RAM monitor is cooperative. Studio telemetry follows the commit, so consult the saved score history if a worker exits between writes. Use the same code and environment on a local filesystem. Arbitrary trainers must supply their own recovery logic.

## Studies 08–11

Launch the current checkout or build a [local offline recording](benchmarks/system/studio/preview.py). Under **Studies**, change the context in study 08 to compare the same 30 datasets with the independent solver. Expand the table for exact accuracies. In studies 09 and 10 the asterisk marks the development choice, including the case where that choice lost on later weeks. Study 11 compares exchange timestamps to message arrival on eight later asset-days. Read the [protocol and limitations](benchmarks/system/auto/STUDIES.md). The older v1.8.0 download predates these studies.

## Research methods

```bash
python -m rigorml methods --audit
python -m rigorml methods "HFT queue position and fill probability" --available book-events
python -m rigorml methods "long memory with causal state resets" --exclude wunder --json
```

The [supplement](ml_system/methods.json) contains 45 inspected source files, one interface-only file, twenty paper-derived tests and three documentation-derived tests. Each code citation pins a commit, path, original byte count and SHA256. The [source audit](benchmarks/system/auto/CATALOG.md) records repository-level license hints and unresolved requests at each pinned revision. Check file-level terms before reuse. No external source code, account history or dataset is bundled here. The interface-only record is visible for audit and excluded from recommendations.

First seal an independent proposal. Then use `methods` alongside `brief --semantic`, `readall`, `research` and `trading research`. The CLI combines word, bilingual concept and character similarity, with a lexical-only ablation via `--lexical`. A missing input is flagged. Explicitly unavailable capabilities are excluded. List protected source IDs and aliases with repeated `--exclude`. For a strict blind task, disable lookup entirely until its rules allow it. The browser starts with 69 curated records. **Open full index** adds 7,966 records, including 414 notebook entries. Install `ml_system/requirements.txt` for that on-demand expansion on the local server. Search uses text and selected bilingual terms. Use the source and domain filters to distinguish a mention from a code review or an author report. Counts are records, not independent profitable systems.

To test feedback, pass `--context context.json --memory history.jsonl` using the [paired comparison format](benchmarks/system/IDEAS.md) and a method ID from this supplement. The adjustment is scoped by domain, metric, direction, baseline, family and data traits. Priority helps choose what to read. A repository claim or competition rank alone carries no measured gain. No card asserts independently verified live profit.

The interface groups runs around common evaluation settings, informed by [MLflow tracking](https://www.mlflow.org/docs/latest/ml/tracking) and [Ray task monitoring](https://docs.ray.io/en/latest/ray-observability/getting-started.html). It separates host saturation from job outcomes following [Grafana's monitoring guidance](https://grafana.com/docs/grafana/latest/visualizations/dashboards/build-dashboards/best-practices/) and treats [resource requests](https://docs.ray.io/en/latest/ray-core/scheduling/resources.html) as scheduling decisions. When testing strategies, compare actual executions with simulated fills and costs before interpreting returns. [QuantConnect reconciliation](https://www.quantconnect.com/docs/v2/cloud-platform/live-trading/reconciliation) describes a separate verification step.

To test keyboard navigation, queue controls, responsive layouts and a read-only restart with a disposable workspace, install Playwright and its Chromium browser, then run `python -m benchmarks.system.studio.portable`. The command starts a temporary loopback server and puts a test job on hold without launching a worker. It verifies successful release, reprioritization and hold requests from the browser, then restarts twice to check queue persistence, redaction and rejection of the old session token. It leaves your active queue alone.

The manual [Studio on Windows workflow](.github/workflows/studio-windows.yml) runs the same check in Chromium, then tests worker lifetime, recovery and replay. If Windows disables page-file counters, the swap value is unavailable and other host metrics remain visible. A workflow file alone does not establish a passing Windows run. To reproduce locally from a checkout in a fresh Python 3.12 environment, run the following commands.

```bash
python -m pip install -r ml_system/requirements.txt -r ml_system/studio/requirements.txt playwright==1.64.0
python -m playwright install chromium
python -m benchmarks.system.studio.portable
python -m unittest -v benchmarks.system.tests.test_process_scope benchmarks.system.tests.test_unattended.Supervision benchmarks.system.tests.test_studio_exchange.HostProbe
```

## Remote handoff

The SSH probe above stays read-only. To release a specific project on another computer, first register its data and card **on that computer**. Install the same checkout and dependencies there. The receiving Studio worker enforces its own resource settings. Keep the queue on a private volume with enough headroom.

```bash
python -m rigorml studio --home /private/queue config --mode balanced --reserve-gib 20
python -m rigorml studio --home /private/queue enqueue /private/table.csv /private/card.json \
  --auto --defer --name "Demand forecasting" --ram 2
python -m rigorml studio --home /private/queue worker
```

Keep the printed ticket. The project is held until released. The worker must stay running separately from the controller. On your computer, use the remote host's existing SSH alias and absolute POSIX paths. Replace `TICKET` and each example path.

```bash
python -m rigorml studio relay release TICKET --peer lab --checkout /opt/rigorml \
  --python /opt/env/bin/python --remote-home /private/queue
python -m rigorml studio relay status TICKET --peer lab --checkout /opt/rigorml \
  --python /opt/env/bin/python --remote-home /private/queue
python -m rigorml studio relay collect TICKET --peer lab --checkout /opt/rigorml \
  --python /opt/env/bin/python --remote-home /private/queue --output .rigorml-runs/collected
```

After a lost acknowledgement reuse the ticket. SQLite records the release once. Retries preserve a later manual hold. If a worker stops during training, check the interrupted job on the compute node. A new ticket means a separate run. A successful collection checks the remote data digest and the choice, summary and report hashes. It saves four private files including the completion stamp. A conflicting local file stops the copy. Source data, model weights, training logs and linked nested reports remain on the host. A full numerical refit still requires the remote project.

Use only a trusted login, registered host key, reviewed checkout and private output folder. Browser requests cannot pass an SSH destination or command. The controller does not install agents, purchase compute or migrate workloads between machines. We verified a Mac controller and Linux worker by dropping the SSH response after its first byte, retrying the same release and collecting identical results twice. Only one job was recorded.

### Choose between two ready machines

Register the same input and card with `enqueue --auto --defer` on both hosts. Use matching code and search depth, with hardware requests appropriate for each host. Start one worker per queue as above. Keep both tickets. Issue the following command on the controller, replacing paths, SSH alias and tickets.

```bash
python -m rigorml studio --home /private/local route LOCAL_TICKET PEER_TICKET --peer lab \
  --checkout /opt/rigorml --python /opt/env/bin/python --remote-home /private/queue
```

The controller checks the input digests, search settings and core source files. Keep package versions aligned. A worker must have a recent heartbeat, free resources and an unpaused queue. A shorter queue takes priority. With equal queues, measured duration breaks ties when both estimates exist. Otherwise more fold workers take priority, then the peer to keep the local computer free. Placement is an admission estimate. The worker checks capacity again at launch.

The controller saves the assignment before sending a release. A local launch waits for the peer to confirm that its copy is parked. If the reply is lost, repeat the identical command with the same tickets. Check the returned ticket on the selected host. A parked copy remains held. Do not register duplicates or delete either queue during recovery. Use the existing relay commands to collect a remote result. Routing schedules a single job on one machine. It does not move data or split one model across hosts.
