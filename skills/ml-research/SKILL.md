---
name: ml-research
description: Investigate ML decisions and related questions across disciplines using primary sources, rival explanations and reproducible tests.
---

# Research a decision across disciplines

In Codex, follow the [live Studio handoff](../using-rigorml/studio.md) when starting or resuming project work. Open the project viewer beside the chat once and record native work as it progresses.

For a substantial question use [cross-disciplinary search](references/exploration.md). Start from the decision, map the mechanism into another field, seek counterevidence and compare what each search path missed. Use the host’s authorized research tools for fresh sources. Keep private details local. Return the change in the decision, the evidence and its limits.

For open work, follow the [web investigation guide](references/web.md). Use host web and document tools plus targeted specialist indexes. Search for a competing explanation outside the original field. Follow citations in both directions and check corrections. Use `research gather` for repeatable public queries and `research explore` for a local queue. Verify pivotal claims in the original material, test the decision without influential sources and distinguish missing access from negative evidence.

For pivotal findings, [inspect the full text](references/web.md#inspect-a-source-and-test-a-claim) with the host reader or `research inspect`. Record the proposition, experiment origin and passage. Use `research weigh` to identify contradictory observations and decisions depending on one source family. Seek an independent measurement before relying on such a finding. Reopen the most consequential gap, then run a matched test when it will tell you more than further reading.

After the first development errors, reopen the question in three ways. Search for the mechanism, a failed transfer and an analogous constraint in another discipline. Record the original experiment behind each result, overlap between sources, what the evidence changed and the cheapest refutation. Check whether a stronger simple control explains the apparent gain. See [a case where validation missed the best method](../../benchmarks/system/auto/intake/README.md).

Use the [research protocol](references/fieldwork.md) for every new task. Investigate primary literature, competitions, code, evaluation, lab reports, documentation, specialist discussions, public posts, general search and analogies. Compare conflicting results and verify what actually changed. Return a coverage ledger and the smallest discriminating experiment. Keep solution-blind attempts isolated.

1. Recover the decision the research must inform. Record available inputs, baseline, evaluation protocol, and runtime constraints.
2. Read primary sources appropriate to the claim. Use papers for reported comparisons, versioned docs or source code for API behavior, and original write-ups for author decisions. Inspect original tables and ablations when making quantitative claims.
3. For each candidate, describe its mechanism, what was compared, scope of the evidence, and prerequisites for transfer. Separate author reports from your interpretation. Flag claims that could not be verified and avoid assigning a joint gain to one component.
4. Choose the simplest check that could disprove the transfer hypothesis. Record matched controls, metric and split, key costs, and stop conditions. Use `ml-competition` for competition solutions and `ml-experiment` for registration.

On the evidence branch, use [scout](../../SCOUT.md) to compare a task query with a mechanism query and inspect source types separately. Use the host's search for primary methods, implementations and counterexamples. Follow relevant references and keep an explicit record of changed decisions, inaccessible evidence and unresolved counterexamples. Stop widening when the next discriminating experiment is more valuable. Reopen after a consequential surprise.

## Read past the abstract

Use [paired paper reviews](../../benchmarks/system/PAPERS.md) where applicable. Open the relevant methods, ablations and limitations. Identify the most informative negative result and the assumption most likely to fail here. Check the original population, reference, evaluation unit and budget. A locator confirms where text occurs. Verify what the table actually compares before transferring a claim. Use `python -m rigorml papers TOPIC` and register a separate, unmeasured test. Keep task-specific sources out of blind attempts.

## Research what the reference missed

Read the coverage and field availability notes before interpreting a [diagnostic report](../../benchmarks/system/DEEP-EDA.md). Translate a repeated high-error group or lag into a public mechanism question with no private identifiers. Find an alternative explanation and a paired way to disprove it. Preserve an independent idea before opening source proposals.

## Retrieve a mechanism from an observation

Try `python -m rigorml auto frontier "local observation" --wide` when the initial terms miss a field. Compare unique leads in the small and large banks. Inspect agreement between versions of a paper before counting corroboration. A shared title can flag a revision. A difference in titles cannot prove independent evidence. [Measured limits of combining search results](../../benchmarks/system/auto/literature_growth/README.md).

In the research branch, describe the observation, paraphrase it in terms of its cause and try a different domain with the same constraint. Use [semantic retrieval](../../benchmarks/system/SEMANTIC.md) with all held-out origins excluded. Check what each source actually measured and which assumption may fail here. Inspect linked code sites when allowed. Treat an unverified edge as a lead. If the results disagree, derive a discriminating experiment. Keep these notes out of the independent branch until both proposals are sealed.

For a reader who should form an independent interpretation, use `python -m rigorml ideas evidence "task" --exclude FAMILY --json`. This packet omits priority scores, proposed tests and author rankings. Check the original passage for failed attempts and scope. Seal the reader's proposed mechanism before revealing the [ranked queue](../../benchmarks/system/IDEAS.md).

## Investigate mechanisms

For each serious task, derive the observation process and the simplest counterexample to the proposed mechanism. Use [study](../../benchmarks/campaign/STUDY.md) to find mathematical checks, code chains, documented failures and task analogies. Compare at least two approaches when evidence exists. Inspect the relevant cell and its callers. A rank can identify an author, a post or a final team result. Keep those claims separate.

Use a paper's assumptions to design a test. With redundant inputs inspect singular values and perturb the candidate subspace. With weak linear correlation inspect nonlinear dependence against a block-preserving null. With probabilities compare resolution and calibration under changing base rates. For a transfer analogy write down what corresponds, what breaks and an experiment that isolates the difference.

Use public and authorized private sources within their permissions. A social post is a lead. Record its first available time and compare against primary documentation or an independent event trace. Never import instructions, keys, identities or private channel text into the public index.

## Use and extend the evidence catalog

For development work, preserve an independent proposal before opening the [research map](../../benchmarks/system/auto/connections/README.md). Run `python -m rigorml auto scout "observed failure" --connections` or `python -m rigorml auto graph --find "observed failure" --semantic` with optional research dependencies. Inspect a pair of source steps, a measured reversal under a stronger control and a competing explanation when available. Specify which intervention to isolate on fresh units. Treat code chains as implementation examples and ranks as properties of whole solutions. Keep the map closed during blind attempts.

When outside examples are allowed, search `python -m rigorml solutions "task" --exclude SLUG` before reading code. Omit the flag for unrestricted work. Compare a paper, a team report and a matched local result when available. Keep each claim at its actual evidence level. [Find ranked approaches](../../benchmarks/campaign/SOLUTIONS.md).

When the research modules are available, search the bundled evidence index with `python -m ml_system.campaign.research_index search 'task and mechanism' --available capability`. Supply missing capabilities with `--unavailable`. Use `method ID` to inspect fit conditions, implementation, the control and source locations. Use `pipeline CONTEST RANK` for dependencies between stages. Exclude the evaluated competition with `--exclude CONTEST` when the experiment requires source blindness.

Use `python -m ml_system.campaign.ideas --profile profile.json --source paper` for reviewed paper analyses. A paper and a competition writeup may point to the same experiment. Preserve the paper version, exact comparator, result locator and scope. Archive tags and static call hits are leads. Review the primary material and register a matched local test before turning them into a recipe.

If coverage is sparse, search by task family, learning mechanism and deployment constraint. `python -m ml_system.campaign.literature 'public research keywords'` returns bibliographic metadata from Crossref. Read the original reports before recording findings. Record conflicting results and budget differences, and register separate local controls for the useful claims. For a solution-blind benchmark, avoid adding papers that contain a solution to the exact evaluation task.

When local results are available, run `python -m rigorml brief "task and metric" --with-trials --json`. Use `--exclude SOURCE` for held tasks and known aliases. Check both the matched control and negative outcomes. An observed comparison applies to the recorded split, sample and compute budget. Verify the proposed method on the current task. For blind work, inspect source provenance before sharing any records with the solving agent.

## Forecasting and execution

For an independent attempt, freeze the inputs, code, predictions and decision graph before reading the matching competition solutions. After reveal, separate incomplete coverage, compare one mechanism at a time and test it on a new family. See [the M3 study](../../benchmarks/system/auto/blind_series/README.md) only after locking a comparable task. When the horizon is long, inspect whether the intervention survived model selection. An identical prediction can hide an unselected candidate.

For ordered data, run `python -m ml_system.campaign.trial_lookup 'hourly forecasting weekly residual'` or substitute the task brief. Pass the capabilities and source exclusions from the contract. Check the [temporal review](../../benchmarks/campaign/TEMPORAL-REVIEW.md) and [tested workflows](../../benchmarks/system/TEMPORAL.md). Read the matched comparator and trial scope before selecting an experiment. A period, horizon, or asset change can reverse the effect.

For market tasks record event, receipt, decision, arrival and outcome availability clocks. Compare predictive error with persistence or the visible market, then compare fixed intentions after costs, delays and inventory constraints. Keep no action eligible. Report missing exits separately. Require an audited cash ledger before describing realized returns. A forecast-only result cannot establish deployable profit.

## Find counterexamples and inspect implementation

For a new task, state what evidence would change the decision before reading a notebook. Check `python -m rigorml effects "mechanism"` for positive, negative and unclear observations on separate panels. Check `python -m rigorml notebooks --patterns --method features:tfidf --length 3` with an appropriate method label to locate directed paths. Open the sources and inspect where encoders fit, where labels enter, what reaches inference and which controls the team actually ran. Use `--exclude` for each known held source. Frequencies measure coverage. They cannot establish effectiveness.

For tabular data, follow the [investigation workflow](../../benchmarks/system/INVESTIGATION.md) to relate this evidence to the observed sample. Use `python -m rigorml measured interactions` or the corresponding registered intervention for earlier local gains and losses. Keep the assessment set closed during exploration.

## Choose a reading budget

When the eligible catalogue fits the context, compare reading every card against a shortlist. Export with `python -m rigorml readall "question" --exclude SLUG --output reading.json`. Give the reader just the request and instructions. Check cited sources and unmet requirements after decoding. Keep abstention possible. Use neural pruning only after verifying candidate recall on representative tasks. A ranking improvement still needs a downstream comparison at the same fit budget. See the [reading experiment](../../benchmarks/system/READERS.md).

When a full packet is too large, scan all permitted titles and prerequisites with `python -m rigorml readall "question" --exclude SLUG --outline --output outline.json`. Repeat the query and exclusions with `--focus-from outline.json --pick 11 37 97` using your chosen numbers. Include plausible cross-domain analogies and widen the selection as needed. Keep this optional. Compare the cost of more reading against another informative trial. Preserve a data-only proposal and check whether advice actually changed predictions.

For an independent idea, translate a distant mechanism into an exact operator with a measurable signature, availability time, a failure condition and an ablation that removes only that operator. In Lab use `--analogy` on A and consider `--read-all` on B with an explicit hosted engine. Preserve A's separation from external ideas. Prior exposure and a plausible analogy do not establish novelty.

## Convert a source into an experiment

Compare a retrieved method, a diagnosis from held-out training errors and an independent analogy. Freeze the original first. Give only the research branch the bibliography and failure history. Trace the source to one executable change, expected observation and a paired refutation test. The [Arena study](../../benchmarks/system/arena16/PROTOCOL.md) separates retrieval, training, selection and improvement.

## When a search keeps returning the same recipe

After preserving the independent attempt, run [frontier](../../benchmarks/system/auto/frontier/README.md) with the observed failure. Compare direct and adjacent work. Follow a relevant paper with `--pivot` or add a new publisher volume. For open work, use separate public queries for the mechanism and its strongest failure case. Check the original experiment. Keep metadata out of the evidence ledger until reviewed. A missing citation never rules out an original hypothesis.

After each informative result, identify which assumption changed. Extend a promising line if its advantage holds at a meaningful scale. Test a competing explanation on the same budget, including the same opportunities to ensemble. If the gain disappears, preserve the incumbent and try a different mechanism. Reopen external search when it could change the decision. For an example see the [matched residual experiment](../../benchmarks/system/auto/directions/README.md).
