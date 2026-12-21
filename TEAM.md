# How much help does one decision need?

[Русский](TEAM.ru.md) · [Task card](examples/auto/team.json) · [Research plan](SCOUT.md) · [Training time](ALLOCATION.md)

Use one host for implementation, evaluation and delivery. A second opinion is useful when it could change the next experiment. A reproducible stack trace usually takes one fix. A model that wins overall and loses on most days deserves a closer look.

> Use RigorML. Keep the final month sealed. Plan the next experiment with a proposed advisory budget. Keep reasoning high for the final decision. Show which roles fit and what each will see. Don't start workers yet.

## Preview locally

From the checkout, copy the [example](examples/auto/team.json) and describe the actual decision. These commands start **zero model calls**.

```bash
python -m rigorml auto team examples/auto/team.json
python -m rigorml auto team examples/auto/team.json --packet solver
```

| Requested profile | First wave | Review | Automatic trigger |
| --- | --- | --- | --- |
| `quick` | Independent solver | Host | Ordinary task without notes |
| `deep` | Solver and optional reader | Critic, then lead | Source notes, shift, fragile estimate, leakage risk or expensive test |
| `team` | Solver, specialist and optional reader | Critic, then lead | Stalled progress, novel problem or contradictory evidence |

`--profile auto` is the default. When the requested team exceeds the allowance, the planner tries withholding source notes and omitting the reader before dropping a review stage. Read `profile`, `reasons`, `waves` and `settings` before proceeding. No worker starts if even the solver cannot fit. Use the host directly for small edits.

**What crosses each boundary?** Everyone sees the decision and declared development evidence. The first wave works independently. The specialist seeks a different mechanism and explains where the analogy breaks. Only the reader receives raw source notes. The critic sees the proposals. The lead also sees the critique and can choose another experiment or abstain. Each returns a decision, evidence, a falsifier and a next test. Detailed critiques are preserved. The next wave is priced again using the actual upstream text. The host checks sources, runs the matched experiment and verifies the result. No vote replaces measurement.

## Separate proposing a mechanism from reviewing the evidence

```sh
python -m rigorml auto team examples/auto/team.json --pilot-table examples/auto/pilot-table.json --evidence-only
python -m rigorml auto team examples/auto/team.json --pilot-table examples/auto/pilot-table.json --structure sequential --preserve-review
```

Use the [matched development table](benchmarks/system/auto/shortlist/README.md) with exactly the same goal and metric as the task. This import is separate from `--study`. With `--pilot-table` the host computes the order locally. Only the critic and lead receive the compact comparison. The first wave receives neither rankings nor table-derived risk labels. Keep candidate names out of the card itself if independent invention matters. The planner can still use those risk labels to size the discussion. No raw target rows or row IDs are sent. Blind mode rejects imports. In a quick plan, the host must inspect the table locally.

With automatic profiles, choose `--structure sequential` for a chain of dependent decisions. This caps the plan at deep. Use `--structure separable` when different explanations can be explored independently. It requests a team subject to the same budget. An explicit profile takes precedence. [Research on coordination](https://arxiv.org/abs/2512.08296) motivates checking the structure of the task. It does not validate these settings.

If independent review matters, `--preserve-review` tries a smaller three-role plan just before falling back to one solver. In quality mode with automatic reasoning it tries balanced effort first for the proposer and then also for the critic. The lead and explicit effort settings stay unchanged. Compare `settings`, `allowances`, `notices`, omitted roles and `reserve`. The planner estimates cost. It makes no claim that extra roles improve a particular answer.

## Choose effort

Start with a local estimate. Omit `--tokens` to view the full team and its proposed allowance. Inspect `settings`, `notices`, omitted roles and `reasons`. Execution and receipt operations require an explicit allowance. A small allowance may remove the reader, independent review or both. The host can always do this work directly.

| `--priority` | Repetitive extraction | Ordinary proposal | Difficult decision |
| --- | --- | --- | --- |
| `quality` (default) | medium | high | xhigh for a risky proposal, max for combined risks |
| `balanced` | low | medium | high for the lead and for high-risk reasoning |
| `fast` | low | medium | high for the critic and lead on risk signals |

`--profile` selects team size. `--priority` controls automatic effort. `--reasoning` overrides that effort for all roles. The fixed levels are `low`, `medium`, `high`, `xhigh`, `max` and `ultra`. Keep `ultra` for an explicit request. An extended derivation, a difficult counterexample or a costly decision with unresolved assumptions may merit it. More thinking cannot supply missing observations. Run the measurement when it would settle the question.

A single novel idea, stall or disagreement raises lead effort to `xhigh`. Add a second risk, such as a costly trial, and the lead gets `max`. The critic uses `max` when an unstable result conflicts with the block-level evidence. Explicit overrides take precedence. These are engineering defaults. The [paired development replay](benchmarks/system/auto/reasoning/README.md) shows why raising effort can fail to improve a decision.

**Model support.** Use the [Codex subagent guide](https://developers.openai.com/codex/subagents) and your own account catalog. Without a local catalog automatic routing stops at high. A requested higher level can be set explicitly. With a catalog, name a model for each role or pass a default. Automatic adjustments appear in `notices`. Unsupported explicit choices fail before dispatch. The catalog describes advertised capabilities. Actual access can change. Keep the catalog local.

```bash
mkdir -p .rigorml-runs
codex debug models > .rigorml-runs/models.json
python -m rigorml auto team examples/auto/team.json --profile team \
  --catalog .rigorml-runs/models.json --model gpt-6.3-astra
```

To use another model for a particular role, merge this fragment into your card after checking model IDs and levels. Per-role settings take precedence. CLI defaults apply if `--model` and a role model are omitted. These options leave the chat settings and training depth (`auto run --effort`) unchanged.

```json
{"roles":{"reader":{"model":"gpt-6-luna","reasoning":"high"},"lead":{"reasoning":"max"}}}
```

**Card fields.** Supply `goal`, `metric`, `unit` including direction, `known_at`, `constraints` and `domain` (general, series, vision, text, retrieval or market). Optional `purpose` is general, competition, production or research. Use single-line text. Add `observations` as strings, `notes` as objects containing `id`, `finding` and `limit`, and `signals` from `routine, shift, fragile, leakage, expensive, conflict, stalled, novel`. For a genuinely independent first pass keep solution hints out of every shared field.

Evidence `mode` defaults to `offline`. In `open` work the host can research first and supply verified notes. Workers only receive supplied material in either mode. `blind` rejects notes and study imports. The host remains responsible for checking access, provenance and privacy. Never include secret data or sealed results. Evidence mode governs sources. Explicit model execution still sends data to Codex.

## Bring one comparison

Use a full [boost-study development report](benchmarks/system/auto/BOOST.md#run-on-your-data) with per-block scores. Pick an ordered pair listed in `comparisons` and a matching card. For the [Seoul example](benchmarks/system/auto/BOOST.md#reproduce-these-development-results) use the generated `long560.json`.

```bash
python -m rigorml auto team examples/auto/team.json --tokens 200000 \
  --study long560.json --pair linear_mean hist --packet solver
```

The equal blend scored 472.58 RMSE versus 475.20 for boosted trees. It won 31 days and lost 33. Omitting one day at a time moved the pooled difference from −8.41 to +3.96. This triggers both `conflict` and `fragile`. Check outage days and horizon errors in the full report before changing the recipe. A deletion range describes sensitivity only.

The importer checks counts, pooled loss and deletion range against the block scores. It keeps missing counts and a digest of the parsed report. It cannot verify the original split or recover row-level mistakes. Inspect the source again if the decision depends on omitted details.

## Check several models without a model call

```bash
python -m rigorml auto team examples/auto/team.json --study long560.json \
  --panel hist linear_mean ridge hist_season --evidence-only
```

The same blend wins on pooled RMSE while winning only 9 of 64 individual days against these three alternatives. Omitting one day changes the winner in 3 of 64 recalculations. Change the comparison set and these counts can change. The local calculation weights by scored rows, uses squared losses for RMSE, checks the reported totals and breaks exact ties in argument order. Dropping `--evidence-only` includes this evidence in a plan. The host must still verify that all methods were evaluated on the same eligible rows.

The `influence` field identifies the largest contribution to the leader's error and, separately, to the margin over the runner-up. The latter divides the absolute difference in that block by the sum of absolute block differences. A positive sign favors the leader. Positions start at one. A zero denominator gives `null`. Inspect the original rows before attributing a cause.

## Would more evidence change the choice?

For ordered development blocks, compare the leaders after 8, 16 and 32 blocks on the same remaining blocks. Predefine the cut points and check their order in the report. Leave at least two blocks after the largest cut.

```bash
python -m rigorml auto team examples/auto/team.json --study long560.json \
  --panel hist linear_mean ridge hist_season --pilot-blocks 8 16 32 --evidence-only
```

The suffix is exposed development data. Keep final scores separate. A unique leader that survives removing any single pilot block and then loses on the common suffix appears in `stable_misses`. The planner flags possible shift. Check coverage, known feature times and changes in operating conditions. Noise alone can also reverse a decision. A grouped fold order need not represent time.

## Does switching models help when labels arrive late?

For a complete time-ordered development panel add `--feedback-lags 0 1 4`. The first pilot length sets the decision date and rolling window. Only fully resolved blocks inform each choice. All policies start on the same block. Lags affect the selection decision alone. `--evidence-only` prints the full path offline. Advisory packets include retrospective summaries, so keep them away from a sealed evaluation. Use the [worked example](benchmarks/system/auto/decisions/README.md) to check where a rule breaks down.

## Run only with permission

Pick one dispatcher. A host with [native subagents](https://developers.openai.com/codex/subagents) can take `--packet ROLE` for each first-wave role and handle review and metering itself. Alternatively use [Codex CLI](https://developers.openai.com/codex/noninteractive) with an authenticated account and support for the flags in the [adapter](ml_system/lab_agents.py). This uses separate ephemeral processes in temporary directories, requests read-only access, disables web search and nested delegation, and rejects unexpected tool events. Review what you send. These precautions do not establish isolation for confidential material.

```bash
python -m rigorml auto team examples/auto/team.json --tokens 200000 --profile team \
  --execute .rigorml-runs/review-01 --parallel 2
python -m rigorml auto team examples/auto/team.json --tokens 200000 --profile team \
  --status .rigorml-runs/review-01
```

- `--tokens` is a **soft** shared scheduling allowance. Default reserve is one sixth rounded up. Override with `--reserve N`. Estimates include serialized prompt bytes, room for upstream answers, 10,000 tokens of CLI overhead per call and [effort-specific output estimates](ml_system/auto/effort.py). They are heuristics. CLI context and reasoning can exceed them.
- Receipts count input plus output once, including cache and reasoning within those totals. Missing optional breakdowns show as `null`. A call or concurrent batch can exceed the allowance. Inspect `above_work_allowance` and `above_total`. The next batch waits if projected work would consume the reserve. Host work outside this command needs separate accounting.
- Serial dispatch is the default. `--parallel 1..3` limits concurrent calls in the first wave. `--timeout` overrides per-call defaults of 4, 5, 10, 15, 20 and 30 minutes from low through ultra. Training has its own deadline.
- Keep the private run folder. It contains model advice. Repeat the same execution with the same plan and code to reuse completed calls. `--status` never dispatches. A failed, unresolved or unmetered call pauses dispatch. Check processes, the provider and receipts before clearing a stale dispatch lock. Never erase a claim to retry. If necessary plan a new run with the reconciled remaining budget. Resume with the original code revision and flags.

### Recover a lost reply

If a trusted external copy of the original result survived, supply `--recover RUN RECEIPT.json` with the same plan flags. The JSON needs the matching `request` hash, original `answer` object, original `usage` counters and `seconds`. This operation imports one matching receipt, checks the budget and starts zero calls. A subsequent `--execute` skips recovered work. The original record stays intact. The status identifies operator-recovered records. A request hash binds the request only. It cannot authenticate the response. If the answer or cost is unknown, leave the run paused. Do not invent a receipt.

[Design background on coordinating researchers](https://www.anthropic.com/engineering/multi-agent-research-system) · [Managing context](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) · [Offline tests](benchmarks/system/tests/test_team.py)
