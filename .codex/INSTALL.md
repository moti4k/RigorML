# RigorML for Codex

## From a Codex desktop chat

Open the target folder in the app and use a [starter prompt](../README.md#add-rigorml-to-your-agent). The agent can handle setup in the same chat. A project link installs instructions. The optional Python environment runs the bundled experiments.

**For the agent doing the setup** · Remember the original project root. If a link already exists, resolve it and check its source before reusing it. For a new installation, clone the public repo into a fresh private subfolder such as `.rigorml-runs/tool` inside the project. Keep the clone, absolute links and run outputs out of commits. Never replace a user's files, environment or existing skills. Use Python 3.12 for the training example. If it is unavailable, report the missing prerequisite. Do not change global packages.

**Already working in this chat?** After linking, read the [continuation guide](../CONTINUE.md) and the checkout's `skills/using-rigorml/SKILL.md` directly. Work from the user's project. Preserve active jobs and recover the evidence before spending compute. Continue the native study in this thread. Skip the demo.

On Windows, use the [experimental PowerShell instructions](../UNATTENDED.md#windows-preview) in the checkout. When local policy prevents symlinks, open `skills/using-rigorml/SKILL.md` there and invoke `rigorml.py` by absolute path with the checkout's virtual environment. Keep the user's project as the working directory for its own data. No administrator access is required for this direct invocation.

From the project directory on macOS or Linux, after reviewing the checkout and its requirements, the steps for a new installation with a training environment are

```bash
git clone --depth 1 https://github.com/moti4k/RigorML.git .rigorml-runs/tool
tool="$PWD/.rigorml-runs/tool"
python3.12 "$tool/rigorml.py" codex --project "$PWD"
python3.12 -m venv "$tool/.venv"
"$tool/.venv/bin/python" -m pip install -r "$tool/ml_system/requirements.txt" -r "$tool/ml_system/studio/requirements.txt"
python3.12 .agents/skills/using-rigorml/run.py doctor
```

Read `.agents/skills/using-rigorml/SKILL.md` directly in this chat if the picker has not refreshed. For the demo only, continue with unused paths

```bash
"$tool/.venv/bin/python" "$tool/examples/research/digits.py" .rigorml-runs/images.csv
python3.12 .agents/skills/using-rigorml/run.py auto unattended start .rigorml-runs/first .rigorml-runs/images.csv "$tool/examples/research/digits.json" --wall-seconds 600
```

Check for `complete` and open the returned report path relative to `.rigorml-runs/first`. Follow its verification instructions from the checkout with the same environment and absolute paths. For an existing project, first identify its data, split, costs and evaluator. Preserve native training code when the card would change the task. [Unattended controls](../UNATTENDED.md) · [Other systems and workflows](../OPEN.md)

## Show the live result in Codex

For an unattended job, ask Codex to open Studio beside the chat. The agent can run this command from the project directory, keeping the process alive while the viewer is needed.

```bash
python3.12 .agents/skills/using-rigorml/run.py studio serve --study .rigorml-runs/first --port 0
```

Use the actual study folder for an existing run. Open the printed loopback address in the built-in browser when available, or provide the link. Verify the score against the printed report. Keep the viewer read-only. Stopping this viewer leaves training alone. Studio needs its own [dependency](../STUDIO.md) even for a read-only viewer or a batch measurement. If the private environment was created for training alone, run `"$tool/.venv/bin/python" -m pip install -r "$tool/ml_system/studio/requirements.txt"` with `tool` set to the linked checkout. A project with its own training loop can use [native monitoring](../STUDIO.md) instead.

If earlier work matters, [open its saved review](../CONTINUE.md#show-the-history-in-studio) alongside the study. Use the receipt retained when Codex made the snapshot.

## Link a separate checkout

Clone once and link each skill directory from the checkout. The installer uses the [Codex skill discovery paths](https://developers.openai.com/codex/skills). It checks for name conflicts before adding links and leaves existing skills intact.

```bash
git clone https://github.com/moti4k/RigorML.git rigorml
cd rigorml
python3.12 -m rigorml codex --project /absolute/path/to/your-project
```

For all your projects choose `python3.12 -m rigorml codex --user` instead. Project links go in `.agents/skills/` at the specified path. User links go in `~/.agents/skills/`. Local symlinks contain absolute paths, so keep them out of source control. The installation requires symlink support. It works without the training dependencies.

Open the target project in Codex. Find **RigorML** or `using-rigorml` in the skills menu. Use the prefix your client shows. If skills do not appear in the current session, restart Codex. Try this prompt.

> Use RigorML to review the training code. Identify the data available at prediction time, propose a split and the cheapest useful baseline, then check whether the exported predictions match the evaluation code.

Use `$rigorml:ml-verify` directly for a code audit. For a project link, `python3.12 .agents/skills/using-rigorml/run.py` accepts RigorML arguments in the current folder. It prefers the checkout’s own `.venv` and falls back to the invoking interpreter. For a global link use `~/.agents/skills/using-rigorml/run.py`. See the [field guide](../GUIDE.md).

For image, text or forecasting research, start with `$rigorml:ml-research`. Compare the [solution paths](../benchmarks/campaign/SOLUTIONS.md) on a related task and request one controlled change. The [field guide](../GUIDE.md#market-data) also covers market-specific checks.

## Update or remove

When upgrading an older installation in place, keep the checkout at its existing path. Run `git remote set-url origin https://github.com/moti4k/RigorML.git` if the origin still points at `moti4k/superml`. Review changes before updating. Run `git pull --ff-only` in the checkout to refresh linked files. Rerun the same installation command to add new skills. The installer retires the old `using-superml` link only when it points into this checkout.

```bash
python3.12 -m rigorml codex --project /absolute/path/to/your-project --remove
# For a user-wide installation
python3.12 -m rigorml codex --user --remove
```

The removal command unlinks only entries pointing to this checkout. Run it before moving the folder. If you already copied skills by hand, back them up and compare their contents before switching to links.
