# Which experiment could change the decision?

[Русский](SCOUT.ru.md) · [Measured limits](benchmarks/system/auto/scout/README.md) · [Existing work](CONTINUE.md) · [Allocate time](ALLOCATION.md)

[Plan roles and review the token allowance](TEAM.md) before dispatch. The scout itself starts no workers.

In Codex, try “Use RigorML on this project. Preserve our best model. Find the largest reproducible failure, research competing explanations and test the strongest next change. Give me the predictions, the evidence and a rollback.” For a competition, supply its link. A signed-in browser and a local API client may have different access. Keep secrets out of the brief.

## One task, one budget

1. **Start or resume.** Recover the native metric, decision time, independent units, deadline, active compute, data rights and delivery format. Ask about only unresolved constraints. Use [continue](CONTINUE.md) for a running project. For a new task start from the sample submission or production contract, and check one complete prediction before scaling. A small repair can skip the rest.
2. **Work independently.** Study fit data for coverage, missingness, duplicate groups, clock drift, target leakage, support gaps, geometry and tails. Examine errors on held training units. Freeze a first solution and explain what would invalidate it. If blind, keep outside evidence sealed throughout.
3. **Explore a second route.** After the independent attempt, run the commands below. Give the solver room for an unlisted algorithm. Keep a second explanation that predicts a different failure. Test the smallest scale at which each idea can work. A long-memory model may need full contexts and several updates before a short comparison means anything.
4. **Reallocate.** Use [fidelity](FIDELITY.md) before trusting pilot rankings. Update [allocation](ALLOCATION.md) with actual costs after each wave. Preserve the incumbent. If progress continues, challenge it on the weakest groups. If predictions converge, change the assumed data process. Reserve confirmation and delivery. A month of calendar time is distinct from a month of compute.
5. **Deliver.** Freeze choices, then evaluate on fresh units, record failures and cost, and keep a reproducible fallback. Use [unattended runs](UNATTENDED.md) only for supported work. The CLI below neither runs agents nor keeps a chat awake.

| Profile | Work to assign |
|---|---|
| quick | Direct solver, compact evidence check and local verification |
| deep | Add primary-source review and challenge the strongest explanation |
| team | Separate solver, reviewer, domain specialist and evaluator. One coordinator controls the shared budget and holds back the audit |

Choose an available host model for the difficulty of the decision. Use inexpensive extraction only when its citations can be checked. Run roles serially if delegation is unavailable or unauthorized. Preserve a genuinely independent baseline before revealing suggestions. The profiles are work assignments, not model switches or spend authorization.

## Research from an observed error

```bash
python -m rigorml auto scout "order book instability" --mode open --profile team --minutes 1440 --reserve 240
python -m rigorml auto scout "forecasting" --also "rolling-window" --kind notebook --exclude m5-forecasting-accuracy
python -m rigorml auto scout "credit risk" --literal
```

All commands are local. Blind mode skips the catalog and reading notes. Offline mode uses local material. In open mode use the host's web search on sanitized public concepts. Check official task rules, primary papers, code and negative results. Follow evidence to specific experiments. Treat social posts as leads. Avoid private queries. Use [frontier](benchmarks/system/auto/frontier/README.md) for papers and [solution contrasts](benchmarks/campaign/SOLUTIONS.md) for competing approaches. Repeat exclusions, including aliases. A slug filter cannot detect cross-references in other sources.

Scout combines a [frozen register](benchmarks/campaign/SOLUTIONS.md) with [additional links and static code paths](benchmarks/system/auto/scout/README.md). Token matches use inverse frequency among matches. Bilingual expansions receive 65% weight. Source type, author comparisons and rank adjust reading order. Prefer one result per contest first. These heuristic weights do not estimate the probability of improvement. Inspect `--kind primary`, `notebook`, `organizer`, `directory` or `lead` separately. Verify ambiguous mentions and authors' reported comparisons before relying on them.

Save a private JSON list of actual notes. Use `--notes notes.json` to see which sources changed a decision and which evidence types merit further checks. The command checks structure only. It cannot certify reading, independence or truth.

```json
[{"url":"https://arxiv.org/abs/1512.03492","kind":"paper","locator":"Abstract, prediction horizon","finding":"The study targets next-tick direction.","limit":"A delayed five-second outcome is different.","decision":"change","before":"Contemporaneous direction","after":"Delayed change with a second latency","test":"Repeat the same forecasts with 500 and 1000 ms entry clocks."}]
```

Use paper, code, rules, counterexample, discussion or benchmark. A change requires before, after and test. Other decisions are retain, reject or unknown. Reopen search if errors contradict the proposed mechanism.

## Monitor a long experiment

For fresh, bounded paired evidence only. Define one observation per independent unit or use a defensible conditional-mean model. Save this first line alone in a new private JSONL file.

```json
{"unit":"new evaluation group","contract":"accuracy gain vs frozen baseline, evaluator v1","alpha":0.05,"margin":0.01,"arms":["custom","linear"],"scope":"prospective"}
```

Run `python -m rigorml auto watch stream.jsonl`. Keep the receipt outside the stream. Append each complete unit once, in arrival order.

```json
{"step":1,"id":"batch-001","gain":{"custom":0.03,"linear":-0.01}}
```

Run `python -m rigorml auto watch stream.jsonl --expect RECEIPT` with the latest external receipt. Replace that receipt after verifying the output. A stale digest cannot detect edits after its prefix. Keep one writer. The caller must enforce timely registration, unit identity and correct metric computation.

For each arm the null says the conditional expected gain given the past is at most the fixed margin at **every** step. Gains must be in [−1, 1]. Each multiplier is `1 + b (gain − margin) / (1 + margin)` for a fixed b in {0.05, 0.15, 0.35, 0.60, 0.85}. Average the five wealth processes starting at one. Under the null each is a nonnegative supermartingale, as is their mixture. Ville's inequality and a union bound give a family crossing probability at most alpha at threshold arm count / alpha. The implementation uses natural logs. [Method background](https://arxiv.org/abs/2010.09686) · [Lean arithmetic checks](examples/research/Watch.lean).

A crossing challenges that null. It gives no guarantee of future performance. Clipping, win signs and per-group aggregation change the question. Reusing the same validation rows, cherry-picking groups or silently restarting with a new family invalidates the interpretation. Budget error across families in advance. For previously seen streams use `historical` for diagnostics only. No automatic promotion.

## If results are sparse

Keep the original results. Ask the solver to translate observed behavior into a separate mechanism query, then try `--also` with that phrasing. Compare both lists and inspect a competing account outside the top five. See the [rephrase diagnostic](benchmarks/system/auto/scout/rephrased.json) and [example notes](benchmarks/system/auto/scout/reading.json).
