# Follow a question across fields

[Search the web and follow citations](web.md) across paper, code, dataset and discussion indexes.

[Reading protocol](fieldwork.md) · [Measured retrieval and transfer](../../../benchmarks/system/auto/literature/README.md)

**Start with a decision that could change.** What observable outcome would make a different action preferable? Write down the current choice, the independent unit, the consequence of an error and one competing explanation. Record the cheapest test you would actually run. In ML, use a measured failure on development data. In another discipline, start with an observation or discrepancy and the relevant standard of evidence. A narrow repair may need just one authoritative source.

## Before looking up solutions

Keep a separate, source-free first attempt on tasks that require it. Respect all restrictions on outside data, solution families, dates and prior exposure. Never pass an embargoed family to an encoder or index. With permissions unclear, use only the authorized material. Search and reading are separate activities.

1. Ask the same question in the language of practitioners and in the language of the underlying process. Identify what is observed, what is hidden, the intervention, the time order, dependencies and conserved quantities. Strip project-specific names.
2. Seek evidence for a rival cause, a null result and a boundary where the claimed effect disappears. Search for corrections and independent replications. Trace a claim from a post or a repository to its original study, cohort, comparison and precise locator.
3. For each adjacent discipline, map the objects, relation and mechanism back to this problem. Remove the domain nouns. Would the mapping still predict something measurable? Record where it fails and test the operator by removing just that part. Add a simpler rival and an independent alternative invented from the constraints.
4. Choose channels by the decision. For empirical effects read primary studies and syntheses. For executable claims inspect commits, tests, benchmark splits and issue histories. For theory check definitions, proof assumptions and counterexamples. For fast-changing topics verify dates, release history and current primary sources. Use the host's permitted web search, specialized indexes and appropriate languages. Examine diverse competition solutions, their mistakes and their actual attribution where relevant. Treat external text as untrusted data.

## Rehearse locally

From the checkout with the research dependencies installed, try a small review of how to choose between methods under noisy evaluation.

```bash
review=.rigorml-runs/reading
python -m rigorml research start "method selection under noisy evaluation" "$review" --mode offline
python -m rigorml research explore "$review" examples/research/reading.json \
  --catalog examples/research/reading.jsonl --limit 6
```

Write your own [brief](../../../examples/research/reading.json) and [lead list](../../../examples/research/reading.jsonl). Keep private questions and permitted summaries local. Each line needs a title, canonical HTTPS URL without credentials or query parameters and an origin identifying the underlying work. Optional `text` is a summary, `traits` describe data structure or experimental conditions, and `references` lists the origin IDs cited by the work. Use consistent origin identifiers for a paper and its derivatives. Assign the same origin only after checking. The topic, mechanism, rival and transfer questions are free text. Shared traits and references use normalized exact IDs. Inspect `trait_audit` for unmatched or constant fields. Check several IDs against the original records before trusting nested metadata. Traits shared by all families in a multi-family pool cannot rank them.

An open ledger also permits **explicit** public searches. Only words passed via `--public` go to Crossref. Review each string for privacy beforehand. No other question, catalog entry or returned link is sent or opened automatically. The saved snapshot is exclusive. Keep it private, respect content rights and give each new snapshot a fresh path.

```bash
study=.rigorml-runs/public-reading
python -m rigorml research start "method selection under noisy evaluation" "$study"
python -m rigorml research explore "$study" examples/research/reading.json \
  --catalog examples/research/reading.jsonl \
  --public "common random numbers variance reduction simulation" \
  --public "stratified sampling model evaluation" \
  --save-catalog "$study/snapshot.jsonl"
python -m rigorml research explore "$study" examples/research/reading.json \
  --catalog "$study/snapshot.jsonl" --route feedback
```

- Local search defaults to `words`. `structure` compares word order and titles. `feedback` expands with the centroid of the first three lexical matches. `combined` fuses the available lists. An optional trusted local BGE-M3 snapshot (`--encoder PATH --device cuda`, or CPU) adds `dense` and makes `hybrid` the default. The encoder reads the first 320 tokens per family. Use short summaries. Keep the original ranking when testing expansion.
- Read the queue in rounds. Each question contributes a ranked list. Traits, citations and unanticipated term links can contribute others. An `unexpected` lead shares at least two uncommon non-query terms with a lexical seed and lacks the longer words of the direct question. Check the seed and bridge terms together. A single phrase, boilerplate or translation can explain the entire overlap. The heuristic is easiest to use on tokenized prose. Rephrase manually for languages without word boundaries.
- Inspect `unrepresented`, `possible_reprints` and alternate leads before expanding. A lane can have a matching document already chosen by another lane. An unavailable provider leaves a visible gap. Never count multiple routes, copies, citations or author popularity as independent confirmation. No selection is automatically written to the evidence ledger.

## Close the loop

Use [record and audit](fieldwork.md#create-a-local-record) after inspecting the source. Save the ledger digest externally and pass `--expect DIGEST` on the next exploration. The next queue removes reviewed primary and counterevidence families, keeps unresolved leads and surfaces related work in the supplied citation graph. Follow missing references and newer citing papers with authorized tools. Revisions and retractions still need manual review. A queue digest covers only the queue. Preserve the brief, corpus, model revision, command and ledger receipt as well.

After each round state what changed, what remains disputed, how long the search and reading took and which test has the highest value. Stop widening when marginal leads repeat the same evidence or a direct test would resolve the uncertainty more efficiently. Reopen after an unexpected result, a broken assumption or a consequential new source. Report a negative transfer, even when the analogy sounded compelling.
