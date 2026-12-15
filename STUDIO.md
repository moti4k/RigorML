# RigorML Studio

[Quickstart](README.md) · [На русском](README.ru.md) · [Evidence and limitations](benchmarks/system/studio/README.md)

Studio follows local training runs and helps decide when a new one fits. Use it from a trusted checkout on a single-user machine. Start with Python 3.12 and the [core environment](README.md#run-a-real-experiment).

```bash
python -m pip install -r ml_system/studio/requirements.txt
python -m rigorml studio demo
python -m rigorml studio serve --work
```

Open `http://127.0.0.1:8765/`. The dashboard starts a small synthetic manufacturing example when resources allow. Use **RU** or **EN** to change the interface. Stop with Ctrl+C. To just look, run `python -m rigorml studio`. Starting a read-only viewer leaves the queue alone. A separate `python -m rigorml studio worker` can run without a browser. Use `worker --once` for a single admission attempt. Exit code 2 means no eligible job.

![Studio on a Linux test host with a synthetic manufacturing experiment](benchmarks/system/studio/desktop.png)

For an offline tour without Python, download the [Studio example](https://github.com/moti4k/RigorML/releases/download/v1.7.0/RigorML-Studio.html). The HTML contains recorded runs and host samples. Live monitoring requires the local server.

## Where to look

| Question | View |
| --- | --- |
| What is running, waiting or blocked? | **Experiments** lists up to 100 local jobs with active jobs first. Select a row to see the request, wall time, sampled process-tree CPU time and peak resident memory. |
| Is the new model better? | The selected Arena run separates search folds, development trials and the held-out audit. The change is in original metric units, signed so that higher is better. Open the decision digest to replay with [Arena](benchmarks/system/ARENA.md). |
| Which process owns the memory? | **Resources** lists live local PIDs belonging to registered trainers. Machine totals include all programs. The host switch changes resource telemetry only. |
| What should I test? | **Methods** shows implementation details, controls, rejection criteria and source links. **Studies** opens the separate published experiments, including per-dataset outcomes and daily market scores. |

CPU, available RAM, swap and free space come from [psutil](https://psutil.readthedocs.io/en/latest/). The disk is the **queue volume**. External datasets or scratch volumes need their own checks. Rates use consecutive host samples. NVIDIA utilization, memory, temperature and power use [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/) where available. Apple Silicon shares system memory. A dash means no reading. The sparklines show recent changes on independent scales. The default sampling intervals are 3 seconds locally, 20 seconds over SSH and 0.5 seconds per supervised process tree. Brief peaks and exited children can be missed. Summed RSS can double count shared pages.

## Schedule local training

```bash
python -m rigorml studio config --mode balanced --reserve-gib 20
python -m rigorml studio enqueue train.csv card.json --name "Weekly demand" --ram 3 --scratch 1
python -m rigorml studio status
python -m rigorml studio pause
python -m rigorml studio resume
```

Use an [Arena task card](examples/arena/card.json) with an explicit metric. Job registration hashes the CSV and copies the card. Inputs are checked again at launch. Training uses the existing offline Arena runner. The optional `--library` adds research context. `--memory FILE` captures an immutable copy of a paired development ledger. Add `--experimental-transfer` only to test reordering under adaptive or uniform policies. Hold the number of fits and the split fixed and retain the result without transfer. See [the comparison](benchmarks/system/studio/README.md).

| Mode | CPU thread budget | RAM budget | Concurrent jobs | Hold new jobs above |
| --- | ---: | ---: | ---: | --- |
| background, default | 25% | 35% | 1 | 70% CPU |
| balanced | 60% | 65% | 2 | 85% CPU |
| maximum | 95% | 85% | 4 | No host CPU threshold |

The queue uses SQLite transactions to reserve capacity across workers sharing one home. It considers the oldest eligible Arena job first. Pausing stops new admissions. Active fits continue. There is a minimum of one thread. The default disk reserve is 2 GiB plus requested scratch. Available RAM must cover the active reservations, the next request and 0.5 GiB spare. This can err on the conservative side. For an identical Arena input, policy, card, thread count and ledger within the last 100 successful jobs, the scheduler increases the request to at least 125% of the largest observed RSS and reports typical elapsed time. It never shrinks the declared memory.

Limits are **admission estimates**. BLAS and OpenMP thread counts are set in the child environment. Trainers may override them or allocate unexpected memory. The scheduler does not impose kernel memory quotas, kill other applications, delete caches or force arbitrary models to checkpoint. In a shared cluster, apply the site's scheduler limits too. Keep other job schedulers and CUDA device restrictions in mind. Each positive VRAM request needs a separate visible NVIDIA GPU below 15% utilization and enough free memory. CPU jobs hide CUDA. NVIDIA index and full UUID allowlists are respected. Set a single device by full UUID if the driver remaps device indices. No GPU work is scheduled on a read-only SSH peer.

## Follow your own trainer

```bash
python -m rigorml studio run --name "Encoder" --threads 2 --ram 4 --vram 6 --wait 120 -- python train.py
```

Run trusted programs only. This command waits in the foreground for up to 120 seconds for admission, then runs the program with its normal local privileges. Commands are never posted from a browser or stored for later execution. Omit `--vram` for CPU. For charts, make the checkout importable and add the following inside a validation loop.

```python
from ml_system.studio.runtime import emit
emit(epoch, "log_loss", float(validation_loss), stage="Validation")
```

Use one writer. Studio reads a bounded tail of up to 200 points, grouped by the most recent stage and metric. Custom metrics are self-reported. Arena publishes intermediate fold scores when proposals are ready, trial scores at the frozen decision and final scores after the audit. Very short runs may finish between two refreshes.

## Storage, recovery and remote access

The default state directory is `~/.rigorml/studio`. For a separate trusted workspace use `python -m rigorml studio --home /private/path serve --work` and repeat the same home in each terminal. Keep the directory private. Each ID has an output log and, for Arena, a run folder. Logs may contain anything printed by the training script. The UI omits logs, commands, CSV paths, raw rows and environment variables. Labels and metrics are visible. Never include secrets in them.

The queue survives a restart. A dead supervisor and missing training PID mark the job interrupted on the next active worker scan. If the decision was already frozen, use its saved digest and `lab arena grade` on the original CSV. If it was not frozen, enqueue a fresh run or supply a trainer's own checkpoint argument. Preserve the failed run for diagnosis.

```bash
python -m rigorml studio serve --peer my-linux-host
```

The opt-in probe sends the bundled [host sampler](ml_system/studio/probe.py) to `python3 -` over an existing SSH connection with strict host-key checking. It reads machine counters only, including a Linux fallback without psutil. It does not install software or submit jobs remotely. To supervise training on a second machine, run its own Studio there and forward the same loopback port using `ssh -N -L 8765:127.0.0.1:8765 my-linux-host` from your laptop. Use an unused port on both ends. Never expose the dashboard on a public interface. Loopback, same-origin checks and a per-session control token assume a trusted local user. They do not authenticate other local processes.

## Research methods

```bash
python -m rigorml methods --audit
python -m rigorml methods "HFT queue position and fill probability" --available book-events
python -m rigorml methods "long memory with causal state resets" --exclude wunder --json
```

The [supplement](ml_system/methods.json) contains 30 inspected source files, one interface-only file, ten paper-derived tests and three documentation-derived tests. Each code citation pins a commit, path, original byte count and SHA256. The GitHub license field is a repository-level hint. Check file-level terms before reuse. No external source code, account history or dataset is bundled here. The interface-only record is visible for audit and excluded from recommendations.

First seal an independent proposal. Then use `methods` alongside `brief --semantic`, `readall`, `research` and `trading research`. The CLI combines word, bilingual concept and character similarity, with a lexical-only ablation via `--lexical`. A missing input is flagged. Explicitly unavailable capabilities are excluded. List protected source IDs and aliases with repeated `--exclude`. For a strict blind task, disable lookup entirely until its rules allow it. The browser library is a full-text browsing surface and shows all sources.

To test feedback, pass `--context context.json --memory history.jsonl` using the [paired comparison format](benchmarks/system/IDEAS.md) and a method ID from this supplement. The adjustment is scoped by domain, metric, direction, baseline, family and data traits. Priority helps choose what to read. A repository claim or competition rank alone carries no measured gain. No card asserts independently verified live profit.

The design separates host saturation from job outcomes following [Grafana's monitoring guidance](https://grafana.com/docs/grafana/latest/visualizations/dashboards/build-dashboards/best-practices/) and treats [resource requests](https://docs.ray.io/en/latest/ray-core/scheduling/resources.html) as scheduling decisions. When testing strategies, compare actual executions with simulated fills and costs before interpreting returns. [QuantConnect reconciliation](https://www.quantconnect.com/docs/v2/cloud-platform/live-trading/reconciliation) describes a separate verification step.
