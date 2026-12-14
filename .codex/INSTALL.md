# RigorML for Codex

Clone once and link each skill directory from the checkout. The installer uses the [Codex skill discovery paths](https://developers.openai.com/codex/skills). It checks for name conflicts before adding links and leaves existing skills intact.

```bash
git clone https://github.com/moti4k/RigorML.git rigorml
cd rigorml
python3.12 -m rigorml codex --project /absolute/path/to/your-project
```

For all your projects choose `python3.12 -m rigorml codex --user` instead. Project links go in `.agents/skills/` at the specified path. User links go in `~/.agents/skills/`. Local symlinks contain absolute paths, so keep them out of source control. The installation requires symlink support. It works without the training dependencies.

Open the target project in Codex. Type `$` to find the installed names. Choose `using-rigorml`. If a namespace appears, use the prefix shown in your client. If skills do not appear in the current session, restart Codex. Try this prompt.

> $rigorml:using-rigorml Review the training code. Identify the data available at prediction time, propose a split and the cheapest useful baseline, then check whether the exported predictions match the evaluation code.

Use `$rigorml:ml-verify` directly for a code audit. For bundled research and training, tell Codex where the checkout is, then follow the [field guide](../GUIDE.md). Run Python commands from the RigorML checkout with absolute paths for your data.

For image, text or forecasting research, start with `$rigorml:ml-research`. Compare the [solution paths](../benchmarks/campaign/SOLUTIONS.md) on a related task and request one controlled change. The [field guide](../GUIDE.md#market-data) also covers market-specific checks.

## Update or remove

When upgrading an older installation in place, keep the checkout at its existing path. Run `git remote set-url origin https://github.com/moti4k/RigorML.git` if the origin still points at `moti4k/superml`. Review changes before updating. Run `git pull --ff-only` in the checkout to refresh linked files. Rerun the same installation command to add new skills. The installer retires the old `using-superml` link only when it points into this checkout.

```bash
python3.12 -m rigorml codex --project /absolute/path/to/your-project --remove
# For a user-wide installation
python3.12 -m rigorml codex --user --remove
```

The removal command unlinks only entries pointing to this checkout. Run it before moving the folder. If you already copied skills by hand, back them up and compare their contents before switching to links.
