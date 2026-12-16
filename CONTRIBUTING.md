# Contributing to RigorML

[Report an issue](https://github.com/moti4k/RigorML/issues) or propose a change with a small reproducible example. Include the skill or command, Python and host versions, expected outcome and observed behavior. Keep credentials, private prompts, restricted datasets and fitted models out of issues and commits.

## What makes a useful contribution?

- **Method or paper.** Give the primary source and a precise locator, the comparator, data requirements, failure modes and a test that could disprove the proposed transfer. See the [research index](benchmarks/campaign/RESEARCH-INDEX.md).
- **Competition solution.** Identify the contest, split, team and ranking evidence. Trace inputs through evaluation and inference. Mark inferred steps, unsuccessful ideas and unresolved dependencies. See the [competition protocol](benchmarks/campaign/README.md).
- **Runner or adapter.** Add a small contract and deterministic tests covering the split, budget, train-only preprocessing, export replay and invalid inputs. Use a held panel to measure model changes.
- **Skill.** Submit one behavior change with a discriminating case. Run the [paired review protocol](benchmarks/kaggle/README.md) with your own model account when appropriate. Keep the rubric and arm assignment hidden from the reviewer.

## Share changes through a pull request

Start a branch from the latest `main` for each independent change. Commit and push at meaningful checkpoints so reviewers can follow the work. Open a draft pull request if tests or experiments are still running. Push follow-up commits to the same branch and update the description when results arrive.

Use the [pull request template](.github/pull_request_template.md) to explain the change and how to verify it. For a model comparison, include the control, candidate, metric direction, evaluation split and compute cost. For documentation or maintenance, omit the experiment section.

## Verify locally

Activate the [Python 3.12 environment](README.md#run-a-real-experiment) and run from the repository root.

```bash
bash scripts/check.sh
```

The offline check verifies the generated files, published summaries and historical planning receipts. It runs the CPU demo twice, checks the selected recipe, then runs the system and campaign suites. Vision and tensor loss tests require the optional `ml_system/requirements-vision.txt` packages. The [GitHub workflow](.github/workflows/checks.yml) uses the core environment on repositories with Actions enabled.

To exercise Studio and the optional time-series diagnostic in the same environment, run the commands below. Check the skip reasons when comparing counts across installations. The vision and tensor tests still need their own packages.

```bash
python -m pip install -r ml_system/studio/requirements.txt -r ml_system/auto/time-requirements.txt
python -m unittest discover -s benchmarks/system/tests -v
python -m unittest discover -s benchmarks/campaign/tests -v
```

If skill metadata changes, use `bash scripts/publish.sh` to regenerate the README table, Gemini context and Cursor manifest. Review the diff before committing. `bash scripts/publish.sh --check` verifies them without modifying your checkout.

Use [full reference verification](BENCHMARKS.md#reproduce) for changes to MLE-bench summaries. Keep the raw external downloads outside the repository. When a comparison fails, preserve the observation and explain whether the change was rejected or remains experimental.

## Refresh visual previews

With the core Python environment active, run `python scripts/generate_chart.py` and `node scripts/render-previews.mjs` from the repository root. Rendering uses Node.js, a local Chromium browser and a temporary profile. Set `CHROME` to your browser executable and `PYTHON` to the environment's interpreter if needed. No account or network is required.

Edit `assets/icon.svg` once. The renderer copies the mark and its viewBox to all nine offline templates before taking screenshots. Inspect the plugin icon and all five previews. Commit the changed templates, PNGs and `assets/previews.json` together. The offline checks verify their hashes and dimensions, read split SVG wordmarks and compare every historical chart score to the table.

## Check a source distribution

Run from a trusted checkout. Pin the full commit independently before
downloading its ZIP and tar.gz from GitHub. Both archives should contain
the same files, executable flags and Git blob IDs. The verifier reads the
archives without extracting their contents.

```sh
python -m benchmarks.release.distribution --commit "$SHA" --zip source.zip --tar source.tar.gz
```

For a stable release use the downloads for the tag, fetch that tag locally,
and place the release assets alone in `assets/`. Build Studio separately
in a fresh trusted checkout of the pinned commit. Run the verifier from a
checkout that contains it.

```sh
python -m benchmarks.system.studio.preview /tmp/rebuilt.html --index
python -m benchmarks.release.distribution --commit "$SHA" --zip source.zip --tar source.tar.gz \
  --tag "$TAG" --assets assets --rebuilt /tmp/rebuilt.html
```

The stable release check expects the Studio HTML and SHA256SUMS, verifies
the plugin versions, and compares the published HTML with the rebuild.
Review inventory changes explicitly. This checks consistency with the pin.
It does not authenticate whoever selected that pin. Run `bash scripts/check.sh`
in an isolated installation and test the UI on the intended platforms too.
