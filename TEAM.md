# How much help does one decision need?

[Русский](TEAM.ru.md) · [Task card](examples/auto/team.json) · [Research plan](SCOUT.md) · [Training time](ALLOCATION.md)

Use one host for implementation, evaluation and delivery. A second opinion is useful when it could change the next experiment. A reproducible stack trace usually takes one fix. A model that wins overall and loses on most days deserves a closer look.

> Use RigorML. Keep the final month sealed. Plan the next experiment with 32,000 advisory tokens. Keep reasoning high for the final decision. Show which roles fit and what each will see. Don't start workers yet.

## Preview locally

From the checkout, copy the [example](examples/auto/team.json) and describe the actual decision. These commands start **zero model calls**.

```bash
python -m rigorml auto team examples/auto/team.json --tokens 32000
python -m rigorml auto team examples/auto/team.json --tokens 32000 --packet solver
```

| Requested profile | First wave | Review | Automatic trigger |
| --- | --- | --- | --- |
| `quick` | Independent solver | Host | Ordinary task without notes |
| `deep` | Solver and optional reader | Critic, then lead | Source notes, shift, fragile estimate, leakage risk or expensive test |
| `team` | Solver, specialist and optional reader | Critic, then lead | Stalled progress, novel problem or contradictory evidence |

`--profile auto` is the default. When the requested team exceeds the allowance, the planner tries withholding source notes and omitting the reader before dropping a review stage. Read `profile`, `reasons`, `waves` and `settings` before proceeding. No worker starts if even the solver cannot fit. Use the host directly for small edits.

**What crosses each boundary?** Everyone sees the decision and declared development evidence. The first wave works independently. The specialist seeks a different mechanism and explains where the analogy breaks. Only the reader receives raw source notes. The critic sees the proposals. The lead also sees the critique and can choose another experiment or abstain. Each returns a decision, evidence, a falsifier and a next test in at most 1,536 UTF-8 bytes. The host checks sources, runs the matched experiment and verifies the result. No vote replaces measurement.

## Choose effort

Set `--reasoning low|medium|high` for all roles or keep `auto`. Automatic defaults use low for extraction, medium for ordinary proposals, high for the lead. A risk signal raises the solver and critic to high. A sole `routine` signal lowers the solver to low. `--model` sets a CLI default. Optional per-role settings in the card override both flags. For example, merge this fragment into your card.

```json
{"roles":{"reader":{"reasoning":"low"},"lead":{"reasoning":"high"}}}
```

Each role also accepts a `model` identifier supported by your account and CLI. Leaving it out uses the CLI default unless `--model` was supplied. The chat model and host reasoning setting stay unchanged. Token pressure removes whole roles before dispatch and preserves the selected effort for retained roles. Training depth (`auto run --effort`), the [research plan](SCOUT.md) and worker reasoning are separate.

**Card fields.** Supply `goal`, `metric`, `unit` including direction, `known_at`, `constraints` and `domain` (general, series, vision, text, retrieval or market). Optional `purpose` is general, competition, production or research. Use single-line text. Add `observations` as strings, `notes` as objects containing `id`, `finding` and `limit`, and `signals` from `routine, shift, fragile, leakage, expensive, conflict, stalled, novel`. For a genuinely independent first pass keep solution hints out of every shared field.

Evidence `mode` defaults to `offline`. In `open` work the host can research first and supply verified notes. Workers only receive supplied material in either mode. `blind` rejects notes and study imports. The host remains responsible for checking access, provenance and privacy. Never include secret data or sealed results. Evidence mode governs sources. Explicit model execution still sends data to Codex.

## Bring one comparison

Use a full [boost-study development report](benchmarks/system/auto/BOOST.md#run-on-your-data) with per-block scores. Pick an ordered pair listed in `comparisons` and a matching card. For the [Seoul example](benchmarks/system/auto/BOOST.md#reproduce-these-development-results) use the generated `long560.json`.

```bash
python -m rigorml auto team examples/auto/team.json --tokens 64000 \
  --study long560.json --pair linear_mean hist --packet solver
```

The equal blend scored 472.58 RMSE versus 475.20 for boosted trees. It won 31 days and lost 33. Omitting one day at a time moved the pooled difference from −8.41 to +3.96. This triggers both `conflict` and `fragile`. Check outage days and horizon errors in the full report before changing the recipe. A deletion range describes sensitivity only.

The importer checks counts, pooled loss and deletion range against the block scores. It keeps missing counts and a digest of the parsed report. It cannot verify the original split or recover row-level mistakes. Inspect the source again if the decision depends on omitted details.

**Context measurement.** With `tiktoken 0.14.0`, `o200k_base` and `encode_ordinary`, the entry instruction went from 1,694 tokens at `319a4ce` to 555. The optional [workflow](skills/using-rigorml/workflow.md) costs another 1,261 if read in full. The example solver requests for `long275`, `long560` and `long374` measured 384, 386 and 370 tokens respectively, excluding the trailing newline. These focus on one comparison. Full reports cover many more decisions. These counts exclude host prompts, tools, reasoning and answers. They establish neither a billing reduction nor a quality gain.

## Run only with permission

Pick one dispatcher. A host with [native subagents](https://developers.openai.com/codex/subagents) can take `--packet ROLE` for each first-wave role and handle review and metering itself. Alternatively use [Codex CLI](https://developers.openai.com/codex/noninteractive) with an authenticated account and support for the flags in the [adapter](ml_system/lab_agents.py). This uses separate ephemeral processes in temporary directories, requests read-only access, disables web search and nested delegation, and rejects unexpected tool events. Review what you send. These precautions do not establish isolation for confidential material.

```bash
python -m rigorml auto team examples/auto/team.json --tokens 64000 --profile team \
  --execute .rigorml-runs/review-01 --parallel 2
python -m rigorml auto team examples/auto/team.json --tokens 64000 --profile team \
  --status .rigorml-runs/review-01
```

- `--tokens` is a **soft** shared scheduling allowance. Default reserve is one sixth rounded up. Override with `--reserve N`. Estimates include prompt bytes, room for upstream answers, 1,500 tokens of overhead and 900 / 2,200 / 4,600 for output at each level. They are heuristics. CLI context and reasoning can exceed them.
- Receipts count input plus output once, including cache and reasoning within those totals. Missing optional breakdowns show as `null`. A call or concurrent batch can exceed the allowance. Inspect `above_work_allowance` and `above_total`. The next batch waits if projected work would consume the reserve. Host work outside this command needs separate accounting.
- Serial dispatch is the default. `--parallel 1..3` limits concurrent calls in the first wave. `--timeout` defaults to 240 seconds per call. Training has its own deadline.
- Keep the private run folder. It contains model advice. Repeat the same execution with the same plan and code to reuse completed calls. `--status` never dispatches. A failed, unresolved or unmetered call pauses dispatch. Check processes, the provider and receipts before clearing a stale dispatch lock. Never erase a claim to retry. If necessary plan a new run with the reconciled remaining budget.

[Design background on coordinating researchers](https://www.anthropic.com/engineering/multi-agent-research-system) · [Managing context](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) · [Offline tests](benchmarks/system/tests/test_team.py)
