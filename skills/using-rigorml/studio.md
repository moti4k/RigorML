# Connect a Codex task to Studio

Start or resume from the user's project root. Keep that working directory across commands. Honor requests to skip monitoring and `RIGORML_STUDIO=off`. Skip this step for questions with no project work, confidential sessions where local display is unsuitable and isolated evaluation runs. Never upload local state.

1. Call `python3.12 .agents/skills/using-rigorml/run.py session open --lang en` once at the start of the task. Use `ru` for Russian. For user links use `~/.agents/skills/using-rigorml/run.py`. If running from a complete checkout directly, use its interpreter and absolute `rigorml.py` path. For concurrent tasks sharing a folder keep a distinct non-sensitive `RIGORML_TASK` value on every invocation of that task.
2. Read the actual JSON `url`. When the Codex in-app browser is available, use the host's `open_in_codex` tool with browser target and right placement. Reuse an existing project tab. Check that the local page or its `/api/state` endpoint answers. Give the user the clickable URL. If the browser is unavailable, give just the local link. On a headless remote host use an existing permitted forwarding route or explain where the viewer runs. Keep it on loopback. Never claim a browser opened without confirmation. If the monitor fails, continue the ML task and disclose the failure.
3. Use the same runner for analyses. `auto brief --track`, `auto continue --save`, `auto track`, `auto unattended` and Studio queue commands attach their own records. For an existing study use `session open --study DIR`. For an existing plan use `--plan DIR`. For a previous review supply `--review FILE --review-receipt SHA256` using the original receipt. Consult [Studio](../../STUDIO.md#project-sessions) for details.
4. For work in a notebook, a native trainer or another tool, publish one concise `session note` at each meaningful change. Include the outcome, next test or blocker, and confirmed measurements if available. Use the user's language. Avoid raw inputs, private names, tokens, file paths, hidden reasoning, untrusted markup and long logs. Compare only the same metric on matched splits. Keep blind evaluations isolated from any prior research. State the evaluation scope and record negative results too.
5. On handoff check `session status` and the last report. Reopen if needed. Leave training intact and the page available. After a checkout or dependency update use `session close` then `session open` to refresh the viewer.

Example of a native update, replacing the example values with measured results

```bash
python3.12 .agents/skills/using-rigorml/run.py session note validation "Development, grouped folds" --metric mae --direction min --baseline 1.24 --value 1.18 --next "Repeat on the next period"
```

`session note` accepts `plan`, `review`, `eda`, `research`, `experiment`, `training`, `validation` or `delivery` and an optional `--status running|done|blocked|failed`. The timeline distinguishes agent notes from command outcomes. A note is a point-in-time update. Use the study or queue for actual process status.
