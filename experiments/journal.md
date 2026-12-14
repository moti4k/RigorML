# RigorML system experiment journal

## 2026-12-08 — S01: evidence-guided search

**Status**: PLANNED

**Hypothesis**: A small pool of evidence-guided choices can allocate a fixed hypothesis-screening budget across preprocessing and model families better than a generic order. Source rank and frequency yield leads. Their predictive value has to be tested on a new split.

**Change**: Compare neutral and evidence-guided recipe ordering with the same per-task search budget, split, candidate bank, screening and confirmation rules. Compare both against a fixed baseline and FLAML. Evaluate the selected single and single-or-equal-blend choice from the same fitted predictions.

**Assessment**: Compare paired held-out scores task by task and report the spread of bootstrap differences. Register all recipes and order before accessing the held-out labels. Record speed and technical failures. Use no evaluation competition's own solution in retrieval. The measured comparison tests the combined mechanistic planner and development-data routing.

**Expected outcome**: More held-out wins than losses against the neutral order. Expect calendar encoding to have a plausible effect on chronological demand and the choice of token representation to matter on short messages. These are exploratory predictions. A model-rank association across contests cannot justify automatic promotion.

**Execution note**: The first invocation completed Titanic's local run, then stopped at the House Prices ARFF parser. FLAML's optional dependencies were absent. Rerunning the same split and settings with dependency and parser fixes. The first Titanic outcome remains in the examiner's logs.

**Promotion protocol**: Frozen implementation in benchmarks/system/promotion.json. Guided search needs an independent credible win, no credible regressions, and positive direction on the two transfer tasks. Run seed 137 as a split-sensitivity check. The initial Titanic point estimate already disfavored guided search, so the subsequent protocol is an audit of whether promotion is warranted, not a fully blind study of the first seed.

## 2026-12-08 — S02: two more Kaggle transfer tasks

**Status**: PLANNED

**Hypothesis**: Group-disjoint validation can distinguish transferable row-local features from competition-specific entity memorization. A separate competition text task can test whether short-text representation results from SMS Spam extend to a different target and metric.

**Change**: Apply the registered controls and search budgets to Spaceship Titanic and Disaster Tweets at seeds 42 and 137. For Spaceship, add matched linear and boosted cabin/expense features to the registry. Score unseen travel groups and drop group, passenger and name IDs. For Disaster Tweets, remove nontext fields, group normalized duplicate messages, and use binary F1.

**Expected outcome**: Record separate single and blend results. Improvement in a mechanism requires a matched outside-fit comparison. Any gain from the routing policy must be interpreted alongside all S01 and S02 results. These public archives are familiar tasks, so evidence concerns held-out rows rather than blind competition medal performance.

## 2026-12-08 — S01/S02 measured outcome

**Status**: COMPLETED

The two-seed run completed all seven tasks. Neutral search beat the fixed baseline 13/14 times and tied FLAML 5–5 by head-to-head counts. Guided versus neutral was 6 wins, 6 losses and 2 ties. The predeclared S01 gate rejected a default-policy change; the repeated regression on Amazon and shared-date Bike panel outweighed the inconclusive original transfer checks. S02 measured a positive cabin-and-expense result on both Spaceship splits. See benchmarks/system/RESULTS.md and results.json.

**Learning**: Prioritizing candidate transformations can displace an entire family with complementary errors. Test family budget separately before generalizing across problems.

## 2026-12-10 — S03: reserve model-family coverage

**Status**: PLANNED

**Hypothesis**: Spend the same four screening slots on one additive learner, a randomized-tree learner, a booster, and one profile-guided candidate. This restores diversity that a mechanism-only order sometimes loses while preserving the ability to test useful task-specific features.

**Change**: Compare neutral, guided and model-family reservation with identical candidates, first-fold screening, confirmation and ensemble acceptance rules. Keep previous Amazon, Bike and Spaceship runs as development references. Test on later dates in two task sources absent from S01/S02, Seoul Bike Sharing and Metro Interstate Traffic. In both, weather is available at observation time; the experiment estimates contemporaneous volume and does not model actual advance weather forecasts. Keep identical dates together, and run seeds 42 and 137.

**Promotion criterion**: Require a positive paired interval on both seeds on at least one independent new source and no repeated credible regression against neutral on either new source. If family reservation has the same roster as neutral, the comparison is a reproducibility check with no evidence for superiority. These chronological seeds share the holdout dates.

## 2026-12-10 — S04: profile the columns the recipe actually sees

**Status**: PLANNED

**Hypothesis**: Guided prioritization should use the cardinality of fields visible to the base model. Names and cabin IDs reserved for row-local transformations can inflate the raw cardinality score and displace the very feature experiment for which they were retained.

**Change**: Leave raw profiling in the trace and compute a second cardinality on the base-model input. Use base-model cardinality for priority decisions by default. Keep a raw alternative in the benchmark for reproducing S01–S03. Confirm on Titanic and Spaceship at both seeds with unchanged fit rows, model recipes and search budgets. This is a technical repair and an already inspected panel can establish routing and score sensitivity, not new independent transfer evidence.

**Expected outcome**: Excluded identifier columns must have no effect on base cardinality or candidate priority. Reserving family diversity should still leave a slot for a domain feature if it has highest applicable priority.

## 2026-12-10 — S03 measured outcome

**Status**: COMPLETED

The two-seed run completed five tasks. Family reservation recovered the neutral solutions on Amazon and the original Bike archive. On the fresh sources, it matched neutral in Metro and lost .02775/.02897 RMSLE in Seoul. The promotion gate rejected the policy. Keep it as an opt-in comparison and retain neutral as default.

## 2026-12-10 — S04 measured outcome

**Status**: COMPLETED

The technical correction removed reserved names and cabin IDs from model-routing cardinality, while retaining raw diagnostics. With this fix the family reservation policy tested the cabin/expense recipe and recovered the prior Spaceship gain at both seeds. Guided Titanic also improved on both runs relative to its previous raw-profile version. Family reservation still fell below neutral on Titanic. The routing fix applies by default. Search-policy promotion remains rejected.

## 2026-12-10 — C01: prospective competition selection and code evidence

**Status**: PLANNED

**Hypothesis**: A solver that commits hypotheses before viewing target-contest solutions can generate more testable, deployment-compatible plans when given general engineering checks. Static evidence from multiple author pipelines can later identify concrete transfer candidates with fewer attribution errors than leaderboard-only review.

**Protocol**: Freeze the most recently closed Kaggle competitions with verified final leaderboards and at least ten teams using one Meta Kaggle snapshot. Freeze the task briefs using organizer material. During planning pass anonymous briefs only, disable browsing, reject observed tool calls, and pin the model configuration. Separate retrieval and unblinding. Use the independent grader and final leaderboard only when an appropriate evaluation path exists. Record access blockers and distinguish local out-of-sample scores, solution overlap and verified rank.

**Promotion**: Compare one implementation change at a time against the same strong control and evaluation split. Freeze candidate policy before a new competition-family holdout. Require multiple independent supported transfer wins, with no credible harmful regressions, before changing defaults.

## 2026-12-10 — C02: staged tabular search on official or open source data

**Status**: PLANNED

**Hypothesis**: Compare a native-category boosting baseline against fold-fitted frequency features, row-local aggregates and an additive family. Grow only the best development branch and test a fixed blend with the alternative family. Useful changes should persist when scores are pooled across folds and on an untouched held panel.

**Protocol**: Pin the ZIP and supplied columns. Exclude submission IDs. Remove post-outcome or timing-ambiguous fields explicitly when using independent original sources. Group exactly repeated feature rows and otherwise use stratified folds. Register fitted transforms inside each fold. Compare variants on the same fit rows, use ROC AUC with average precision as an imbalance diagnostic, and freeze one selected recipe before scoring the local holdout. Label results by source: competition train holdout or independent source holdout. No test-score feedback in selection.

**Planned trials**: 31-leaf boosting control, fold-local categorical frequencies, causal row-local calendar or service-rating aggregates when the corresponding inputs are present, and regularized one-hot logistic regression. Round 2 retests the best tree representation with a prespecified larger leaf budget. A fixed 75/25 probability blend is considered only when it improves pooled development AUC and a majority of folds. Use a minimum improvement of 0.0005 to change the incumbent.

## 2026-12-10 — C03: compare XGBoost and label-safe category statistics

**Status**: PLANNED

**Hypothesis**: The blinded Credit Card Fraud plan proposed grouped category risk estimates. A public independent implementation later reported a benefit from fold-fitted target means in a wider pipeline. Test whether hierarchical category interactions help an otherwise unchanged XGBoost model. Separately compare the second model family against the C02 control on identical splits.

**Protocol**: Use only official training labels. Preserve outer and development partitions from C02, the 180,000-row cap and seed 42. Add smoothed statistics for categories and declared pairs. Compute training encodings on disjoint inner folds and inference encodings using only the fitted rows. Keep model parameters equal between the two runs. Freeze the winning recipe using development AUC and majority-fold direction. The repeated local holdout is prior development exposure for the research program.

**Source**: https://github.com/jamesaycheese/kaggle-credit-card-fraud. Its reported score changes are author observations, and some comparisons involve additional data. C03 isolates the encoding within our own XGBoost recipe.

## 2026-12-10 — C04: scaling an unchanged recipe

**Status**: PLANNED

**Hypothesis**: More training rows improve the unchanged 75/25 native LightGBM and logistic blend. Test the scale effect independently of feature selection. Compare the earlier 180,000-row fit with the complete development partition on the same local holdout, then refit the unchanged blend on all labeled training rows solely to generate a submission file.

**Protocol**: Pin the C02 recipe, seed, preprocessing, data source, holdout digest and fixed weights. Score the full-development fit before seeing any test result. The full-data export uses no contest test labels. Retain the prior CSV and record separate training row counts and SHA256 values.

## 2026-12-10 — C05: nonlinear additive risk model

**Status**: PLANNED

**Hypothesis**: Linear raw-feature risk is useful on card transactions. A smooth additive extension can improve ranking without the variance of deeper tree interactions. Model missing values and categorical features as in the linear control.

**Protocol**: Match C02 input and folds. Add fold-fitted cubic spline bases for eligible continuous columns with enough distinct quantiles. Keep raw linear features as a bypass. Compare the existing 75/25 blend to one with the same boosted member and the spline additive member. Select before the reused holdout, require +0.0005 pooled AUC and improvement on at least two folds. Export a full-data candidate only if the challenger clears the gate.

## 2026-12-10 — C01 through C05 outcomes

**C01 completed**: fixed the 10-case cohort from a complete public Meta Kaggle snapshot. Recorded nine source-blind plans and 219 source files indexed across 28 competitions. Access checks established that one authorized competition archive was available for training. The XGBoost target-statistics idea independently appeared in the blind plan and an open implementation, substantiating method overlap only.

**C02 completed**: moved Credit Card Fraud local AUC from .94146 to .94334 with the 75/25 boosted and logistic blend. The independent fraud original favored the linear control over boosting; the original airline table kept LightGBM. The measured maximum on those two sources is unrelated to the competition rank.

**C03 completed**: cross-fitted target means reduced pooled XGBoost development AUC from .94276 to .94239, losing all three folds. Its small local holdout improvement had a paired interval spanning zero. Kept raw XGBoost within the matched comparison.

**C04 completed**: increasing fitting rows from 180,000 to 524,970 raised the frozen blend's local AUC from .94334 to .94523. Exported the reproducible full-data recipe with 699,960 training and 299,984 inference rows.

**C05 completed**: nonlinear splines gave an exploratory .94543 on the reused holdout, with only +.00016 pooled development gain. The policy's threshold kept the existing recipe and its full-fit CSV.

**Public versus final**: the two official boards matched 3,769 team IDs, with zero common top-ten entries. A direct score on the appropriate hidden split remains pending.

## 2026-12-10 — C06: run the simulation modality locally

**Status**: PLANNED

**Hypothesis**: In the official open orbital strategy simulator, prioritize high-production destinations and estimate their future positions from public current state. Evaluate static nearest-first, production-aware static, and production-aware orbital policies. Add one mechanism at a time.

**Protocol**: Pin the public official interpreter files. Keep the environment seed invisible to policies. Compare against the official starters in two- and four-player modes and reverse seats on the same seeds. Use development seeds 100–103 for candidate selection. Freeze the winner before evaluating distinct seeds 200–207, including a fixed, locally implemented static opponent on that panel. Record terminal game outcomes and per-turn runtime. These are local simulation results.

**C06 execution note**: The first smoke import discovered two packaged reference JSON dependencies. The pinned manifest now includes both. A single smoke match verified state and reward handling. The development panel includes both the official starter and the fixed static production policy to reduce saturation against one opponent. This was fixed before any scored panel ran.

## 2026-12-10 — C07: resolve the date-field discrepancy

**Status**: PLANNED

**Hypothesis**: The plain competition submission deadline gives a better match for the requested most recent closed leaderboard cohorts than a model-delivery or administrative cutoff.

**Protocol**: Keep the original frozen cohort and results. Freeze a second cohort on Meta Kaggle DeadlineDate using identical date, team count and verified-final filters. Reuse earlier blind plans for unchanged tasks. Add anonymous contracts for the four new cases before reading participant solutions for those cases. A repeated plan on a different case ID would not count as a new independent result.

## 2026-12-10 — C08: symbolic program search on organizer ARC-AGI-2 data

**Status**: PLANNED

**Hypothesis**: A small compositional vocabulary can solve more tasks than direct geometric transformations alone at a bounded CPU cost. Fit recoloring, geometric transformations, output rescaling and shape operators to each task's demonstrations only.

**Protocol**: Pin the organizer's open dataset. Evaluate ordered program tiers on 120 deterministically sampled public training tasks. Select one search tier before running the official open evaluation directory. Budget two distinct answer attempts per output and report both output-weighted and task-weighted exact match. The open panel is separate from the hidden competition sets.

## 2026-12-10 — C06 through C08 outcomes

**C06 completed**: on its sealed evaluation maps, the orbital policy won 42/48 local matches versus 32/48 for the nearest-first control. The result is evidence about the fixed opponent panel, not Kaggle Elo. The lightweight interpreter wrapper's initial imports needed two additional pinned JSON files from the same commit.

**C07 completed**: preserved the mixed closure freeze and created the newer submission-deadline-only cohort, which replaced four tasks. The corrected cohort reuses six initial plans and adds four new isolated plans. All ten plan-to-task hashes are published.

**C08 completed**: shape and color operators fit two more observed development queries than direct geometry but solved zero open evaluation queries. Record failed transfer. The next solver hypothesis requires object interactions or richer synthesis and an evaluation split insulated from choices informed by this run.

## 2026-12-10 — C09: stratified code corpus expansion

**Status**: PLANNED

**Hypothesis**: Broad coverage by year and contest category provides technique leads that the current featured-winner-heavy corpus misses. Distinct authors and source lineage should remain visible where the competition placement of the actual code is unknown.

**Protocol**: Freeze a round-robin plan from the official catalogue. Search public Python work in the official scoped API, then save at most one code snapshot per contest in the first harvest. Preserve source, hash, version, votes and parent references. Use bounded pacing and stop on provider or access errors. Respect a resumed ledger and never promote votes or a public code score to a final placement. Evaluate code observation counts separately from planned or metadata-only rows.

## 2026-12-10 — C10: prospective rank blending transfer

**Status**: PLANNED

**Hypothesis**: Averaging two model percentiles can reduce differences in output scale under an ordering metric. Test that mechanism against an equal blend of the same model probabilities. Learn the percentile transform from a labeled-source calibration partition without using its labels or the held score distribution.

**Protocol**: Freeze Spambase, Phoneme and Madelon from OpenML as separate confirmation families; test seeds 71 and 283 with matched fit, calibration and evaluation rows. Use the same LightGBM and logistic predictions for both controls and the challenger. Group exact feature duplicates before splitting. Measure ROC AUC with paired resampling by held independent units, and report average precision. The policy requires a positive paired interval on both seeds in at least two families and no credible regression. No model parameters or blend weights change after this registration.

**Sources**: Public Kaggle blend implementations use rank operations. The experiment adapts them to per-row inference via a fit-only empirical distribution and tests the resulting policy independently rather than inferring a gain from public notebook scores.

## 2026-12-10 — C10 outcome and C11: adapt component weights

**C10 completed**: No family confirmed a positive effect. The percentile blend reduced AUC on both Phoneme splits, with both paired intervals below zero. One Spambase seed also showed a regression. Both Madelon intervals crossed zero. A second execution reproduced every held prediction hash.

**C11 hypothesis**: Preserve component score scales and adjust their relative contribution only when calibration AUC gives a clear reason. Match the fixed 75% LightGBM and 25% logistic blend that was selected on previous Fraud development. Choose the tree weight from 0.25, 0.5 and 0.75 only on a separate calibration partition. Keep 0.75 unless the best alternative improves AUC there by at least 0.005. Ties favor 0.75, then 0.5.

**C11 protocol**: Register three previously unused OpenML families, using the same paired bootstrap gate as C10 and seeds 71 and 283. Run both models with identical configurations and fit partitions for the two arms. Confirm on held rows, allowing exact ties when calibration preserves the control. No refit or changes after viewing held AUC.

**C11 completed**: The alternative changed the default weight once, improving Credit-g by 0.01440 AUC with a paired interval spanning zero. Five trials tied exactly. The promotion gate found zero confirmed families and zero credible regressions.

## 2026-12-10 — C09 measured coverage

The first Kaggle collection stopped at HTTP 429 after retaining 55 code snapshots. The resumed batch increased the total to 108 eligible snapshots from 123 inspected contests, with three seconds between requests. The pinned DrivenData archive added 206 fetched files and Codabench added 1,654 public metadata rows. The merged static index covers 533 parsed sources, 167 contests, 144 attributed placements and 1,701 observations. Two source receipts could not be structurally parsed; 26 individual code units were skipped. Retain the full machine-readable coverage receipt and role-specific count boundaries.

## 2026-12-10 — C12: interactive exploration on ARC-AGI-3

**Hypothesis**: Observation history can separate ambiguous visible states, and a shallow graph of observed transitions can route the policy to unexplored actions. The frozen anonymous plan proposed both mechanisms before review of participant solutions.

**Protocol**: Pin the organizer's simulator and freeze the 25 public game versions without playing them. Use a deterministic hash order for 12 development IDs and 13 confirmation IDs. Compare uniform actions, per-frame novelty, novelty with the last frame and action, and a bounded route to the nearest observed state with unexplored actions. All policies use the same legal click grid and 384-call limit per game and seed, including resets. Use seeds 41 and 83. Clear policy state when the level changes or a lost game restarts. Select by mean development scorecard score and confirm against the novelty control. Break ties in favor of retaining the control and then simpler variants. Report the organizer's offline score and game-paired uncertainty as public development evidence.

**C12 completed**: The novelty control scored 0.03980 on development, with two levels across 24 runs, and remained selected. Confirmation on 13 new public game IDs yielded zero levels across 26 runs. The graph triggered zero route calls in its 24 development runs. All 122 traces and scores replayed exactly. The smoke check identified multiple SDK scorecard records from reset handling; the evaluator uses the official per-environment aggregate. The final Kaggle top-ten cutoff of 53.01 refers to the organizer's private population.

## 2026-12-10 — C13: exploration coverage and object-aware clicks

**Hypotheses**: An individual click grid may cause the policy to exhaust the action budget before testing every action family. Count action types first and positions second, and check whether it enables routes. Separately, keep the same number of click choices but replace up to 48 grid points with representatives of colored connected components observed in the current screen.

**Protocol**: Reuse the pinned C12 game populations, seeds and action budgets. Compare plain novelty, novelty with object-aware clicks, novelty balanced by action type, and balanced novelty with routing. Balanced novelty and balanced routing keep the same action candidates. The object variant keeps the ordinary novelty rule. Select by development score only and compare the selected recipe to novelty on the 13 previously measured public games. Preserve the prior exposure and count actual route calls. A confirmed transfer requires a positive paired interval across game IDs.

**C13 completed**: Object-aware clicks raised development score from 0.03980 to 0.29486 and reached three rather than two levels. Both arms had zero score and zero levels on the 13 public confirmation IDs. Instrumentation reproduced the action traces and established that the balanced graph reached its search trigger 739 times but found no route to a known state with an untested action type. The original graph had zero triggers.

## 2026-12-10 — C14: standardized MLE-bench replay

**Hypothesis**: Group-aware supervised selection and fold-fitted spaceship features can outperform a fixed linear recipe on the standard MLE-bench Spaceship Titanic split. An explicitly separate challenger tests whether predictions improve on passengers whose group is observed with labeled outcomes in the supplied training data.

**Protocol**: Pin the MLE-bench preparation and accuracy grader. Require all published prepared-file checksums. Fit and select using only the prepared public training split, with the same group-aware internal protocol across supervised arms. Freeze the guided and neutral recipes and refit on all public training rows. For the only extra challenger use `(4 * guided_probability + sum(training_group_labels)) / (4 + training_group_size)`; unseen groups preserve the guided prediction. Freeze CSVs before the grader sees them. Report accuracy and group-paired intervals on the MLE-bench holdout with overlapping and disjoint passenger groups shown separately. This data source previously appeared in a different internal benchmark split. The MLE-bench test is sampled from Kaggle training data.

**C14 completed**: Exact benchmark preparation matched all four published file checksums. The guided recipe reached 81.95% against 78.97% for neutral boosting and 77.59% for the linear baseline. The guided-minus-neutral group-paired interval was +0.91 to +5.40 percentage points. Conditioning on training-group labels decreased accuracy to 81.03%, with zero changes on disjoint groups. The independent scoring process and repeated isolated fit verified all four prediction hashes. The main-suite Spooky Author Identification archive remained inaccessible with HTTP 403.

## 2026-12-10 — C09 second collection batch

The 240-contest batch completed with 179 additional public notebook snapshots and no provider stop. A read-only ledger snapshot rebuilt the combined index and SQLite integrity checks passed. The index contains 712 files, 341 distinct provider/contest entries, 49 identified techniques and 2,625 static observations. The live ledger and immutable export were preserved separately. The remaining 2,908 registered contests are queued through the same official API with the three-second interval.

## 2026-12-10 — C15 Kaggriculture

The anonymous case plan proposed forecasting sale prices from earlier quotes and pricing the producer's own effect on later market quotes. Test both in the pinned official interpreter with a shared crop, cash and route policy. Restrict production to the three single-harvest crops. Each arm waters and routes the same way, sells from the shed and compares sale value per day before planting.

Freeze one control using the current quote, one arm using a causal blend of current and earlier daily quotes, and a third applying a marginal-volume correction to the same causal quote. Record the observed next-harvest price error as a mechanism check. Choose by development win equivalents, then compare against the control on new seeds with both seats and a stronger adaptive opponent. Report wins, draws, margins, a seed-paired interval and action latency. The official tournament uses matchmaking and Bradley–Terry ratings.

**C15 completed**: All 432 match traces, daily quotes, outcomes, and terminal balances reproduced. Causal smoothing changed no actions and increased price MAE for all three crops. The volume policy had 89.58% confirmation win-equivalents against 87.50% for the matched control. The seed-paired interval was −4.17 to +8.33 percentage points. All changes in win rate came against the fixed melon opponent. The interval crosses zero.

## 2026-12-10 — Blind mechanism audit and C16

The isolated Eedi and NFL Contact Detection plans and their graphs were committed before reviewing participant solutions. A ranked reference graph was constructed from each top-five team and Eedi rank 8 with code and author reports identified per node. Recurring gaps were listwise ranking and trainable retrieval on Eedi, plus target-pair masks and learned multimodal stacking on NFL.

**C16 registered**: Isolate negative selection on BEIR SciFact and FiQA. Hold the 50 candidates, lexical features, logistic model, seed and counts fixed. Compare the nearest five unjudged or zero-rated candidates with five randomly selected from the same eligible pool. Exclude all known positives. Train on official train qrels and score on disjoint test queries with nDCG@10 and a paired query bootstrap. A positive conclusion requires intervals above zero in both seeds and both collections. This is a supervised reranking test; training a dual encoder would require a separate experiment.

**C16 completed**: Hard-only negatives reduced nDCG@10 by 0.07315 to 0.07752 for SciFact and 0.00937 to 0.00956 for FiQA compared with random negatives from the same pool. The four query-paired intervals exclude zero. Both logistic rerankers severely underperformed simple lexical candidate ordering on FiQA. The repeat matched scores and prediction rankings for all arms. The reference method remains a hypothesis for representation learning. The default experiment guide now requires lexical controls and candidate recall diagnostics for staged retrieval.

## 2026-12-10 — C17 ARC-AGI-2 object-relative synthesis

**Hypothesis**: Explicit object selection and transformation improve upon whole-grid shape and palette search. Diversifying attempt two across operation families improves ambiguity coverage under the same two-attempt scoring.

**Protocol**: Use the existing anonymous case-101 plan and the pinned ARC Prize public release. Freeze a new hash split of the training directory outside the previously used 120-task development sample. Use 160 tasks for development and 160 for once-only confirmation. Report the 120 organizer evaluation tasks with prior aggregate exposure as a separate panel. Compare the original shape-and-color recipe, a single-step object grammar, and the same grammar with diverse second attempts. Search may inspect only known demonstrations and test inputs. Score submissions independently from inference, using exact pass@2 over individual outputs. Register and freeze the development selection before opening confirmation scores. Rules may generalize across current-task demonstrations but have no test-label or task-ID-specific logic.

**C17 completed**: Objects won 7/170 development outputs against 5/170 for the array control and met the frozen two-hit gate. Alternate ordering of the second attempt yielded the same development predictions. Both fitting arms tied at 5/167 on the separate public-training confirmation and 0/167 on the reused organizer-public evaluation. No candidate in the full pool recovered a correct answer on the organizer-public panel. The isolated repeat denied network and reference access and reproduced seven prediction digests. The object extension is retained as a research baseline without promotion.

## 2026-12-10 — C18 external symbolic ARC reference

AlexNot adds parse selection, learned-on-demonstrations program synthesis with a compression objective, and posterior-based aggregation. Register the authors' unchanged default CPU implementation as an external baseline. Exclude both its shipped task labels and the organizer labels from its execution sandbox and pass only C17's same scrubbed organizer-public inputs to it. Freeze predictions before applying the same evaluator. Keep the two solvers' compute budgets, provenance and prior public exposure visible.

## 2026-12-10 — C19 compute allocation transfer

**Hypothesis**: Redirecting a fixed selection budget toward promising candidates can increase independently scored quality. ARC leaders allocate inference dynamically. This experiment evaluates a related selection mechanism for boosted trees. Hyperband motivates the budget accounting and fixed stage schedule.

**Protocol**: Pin three previously untested OpenML families. Use the same eight LightGBM candidates, preprocessing and partition for uniform allocation and successive halving. Uniform allocation screens all eight at 96 iterations. Racing allocates 48 to eight, 48 more to four, and 96 more to two. Each arm selects on the same development rows, then performs one fresh 192-iteration fit without looking at held labels. Both arms have a 768-iteration nominal screen budget and the same final fit allowance. Run two repeats per family. Electricity uses whole-day temporal splits and day-paired uncertainty. Track achieved iterations for every candidate, runtime and held metrics. No policy adaptation after scoring.

**C18 completed**. AlexNot hit 21 of 167 outputs and the matched C17 baseline hit zero. The same 120 organizer-public tasks were graded with the same exact two-attempt metric, with a paired gain interval of +6.82 to +19.66 points. The pinned reference consumed about 859 seconds of elapsed time across four workers. Four task processes reached the outer timeout. The result supports using the stronger reference for subsequent ablations and leaves budget-matched mechanism effects unresolved.

## 2026-12-10 — Sealed train and grade integration

The Electricity contract passed the full workflow with held labels and the source CSV inaccessible to the fit process. The linked local code index provided 15 observations across four reported hypotheses. The selected linear recipe refit on 33,840 permitted rows. The independent grader returned 0.83731 AUC on 11,376 later rows. A separate regression test removes the private panel during fitting, proves the frozen recipe can be resumed without rerunning the search, checks byte-identical exported predictions on resume, and checks that altered held labels are rejected.

**C19 completed**. All six held prediction files reproduced exactly. The two screening policies spent the same 768 rounds and refit with 192 rounds. Racing improved one Electricity window by 0.00862 AUC with a positive interval and lost 0.00250 AUC in the second MagicTelescope repeat with a negative interval. No family passed both confirmation repeats. Retain the uniform policy for this grid. LightGBM required position-preserving feature aliases for the telescope source's colons. The technical correction was made before scoring and verified by replay.

## 2026-12-10 — C20 resources and routing in Kaggriculture

**Hypothesis**: Coordinating multiple daily workers over distinct crop jobs increases harvested volume and terminal bank balances. This tests a missing resource-allocation mechanism in the frozen blind plan and the prior no-hire policy. The matched no-hire routing arm separates the new scheduling rule from the effect of worker capacity.

**Protocol**: Reuse the pinned Kaggriculture interpreter and prior rolling-volume controller. Keep crop scoring and cash reserve fixed across candidate crew variants. Compare zero, one and two hired workers at the same nine-plant cap. Compare fifteen against nine plants with two workers. Freeze development seeds, confirmation seeds, mirrored seats and separate scripted opponent suites before opening scores. Choose by development win equivalents and bank margin, then report paired confirmation intervals and per-opponent scores. The measured result applies to this local league.

**C20 completed**. The preselected two-worker 15-plant recipe won 72 of 96 held matches. The prior control won 26 and drew 20. Both two-worker variants lost to the flexible three-worker script across all 24 matched seeds and seats. At that opponent, the 15-plant arm had a worse bank margin than the 9-plant arm. The no-hire routing ablation also lost to the prior control. All 660 functional traces reproduced; a separate check recomputed outcomes from terminal banks. [C20 report](../benchmarks/campaign/reports/kaggriculture-c20-20261210.json)

### Idea catalog audit and C21

- Snapshotted 1,178 source files across 793 competitions with 4,481 code observations. Verified the rebuilt SQLite integrity.
- Audited organizer-published M5 Accuracy source for ranks 1, 2, 4 and 5, plus author reports for ranks 3 and 7. Pinned evidence for six dependency graphs. Added 15 experiment cards mapped to M5, Eedi, NFL and ARC nodes.
- On 16 authored profiles, adding declared data prerequisites improved mean nDCG@3 from 0.747 to 0.945 where a relevant idea existed. Incompatible suggestions in the top three went from 12 to 0. These are lookup results.
- C21 compared the same weekly HistGradientBoosting forecaster on 13 UCI Bike Sharing origins. Calendar features changed MAE from 61.28 to 60.93. The paired origin interval of −2.23 to +1.31 did not meet the registered confirmation threshold. The 47 holiday hours warrant a larger follow-up.
- [Lookup and reproduction](../benchmarks/campaign/IDEA-LOOKUP.md), [M5 audit](../benchmarks/campaign/M5-NOTEBOOK-AUDIT.md), [coverage receipt](../benchmarks/campaign/coverage-idea-catalog-20261210.json).


The public notebook collector resumed from its existing ledger after a transient connection failure. The rebuilt code index verified 1,220 files across 826 competitions and 4,654 static observations, including nine code files audited for M5. One 14.4 MB M5 notebook remains covered by the manually-reviewed graph and is above the static index file cap. [Coverage receipt](../benchmarks/campaign/coverage-post-c20-20261210.json)

## C22 sealed fit budget and export verification

Replaced the additional inner holdout in the default sealed path with the prepared development folds. The registered path persists model-fit attempts, counts interrupted attempts and resumes from validated checkpoints. The selected recipe and matched baseline are refitted and exported before the grader reads held labels. An export check runs separately with the private targets, source files and network denied.

Electricity, Spaceship Titanic and SMS Spam used the same held rows across versions. The fit counts changed from 9/19/13 to 9/9/9. Electricity AUC improved by 0.01528. Spaceship accuracy declined by 0.00228 and SMS average precision remained equal. The three experiments assess the workflow on three different local task structures. [C22 results](../benchmarks/system/RESULTS.md#c22--budgeted-sealed-execution)

## C23 evidence-based candidate allocation

Added a guarded evidence slot to the sealed workflow. A ranked and applicable card may offer one locally implemented recipe, holding the first guided control and the slot count fixed. Sources from the destination contest are excluded. Explicitly registered categorical values are now preserved during CSV ingestion, including numeric codes.

Across six tasks and two seeds, C23 changed ten of twelve shortlists under the same fit-attempt limit. Four forecast comparisons had negative paired intervals. The text and typed access-control results did not meet the promotion rule. The low-cardinality Spaceship control reproduced guided predictions. The three bindings retain scoped negative or inconclusive evidence. [C23 report](../benchmarks/system/RESULTS.md#c23--one-executable-idea-at-a-fixed-screening-budget)

The next completed notebook collection batch increased the verified index snapshot to 1,254 files in 860 competitions, with 4,808 static observations. [Coverage receipt](../benchmarks/campaign/coverage-c23-20261210.json)

## C24 Gemma paper-track trace audit

The authenticated Kaggle CLI listed files but denied direct requested files in four remaining cases. The paper and robotics listings exposed a placeholder. Used the published author traces for an independent paper-track calibration audit with 1,350 episodes, 150 tasks and 11 repositories.

Verified the strict verdict definition, paired effects and a repository-held configuration policy. Lowering the thinking cap from 4,096 to 1,024 produced 48 passes in both arms, with nine gains and nine losses. The three-arm repository-held policy also tied fixed D69 and exchanged ten gains for ten losses. Neither policy was promoted after the two-arm, temperature-matched seed replication. The clock-notice comparison was sensitive to the reference seed and temperature. Repeated the audit byte for byte and associated this scope with the frozen paper-track case. [Report](../benchmarks/campaign/reports/gemma-trace-audit-c24-20261210.json) · [Access audit](../benchmarks/campaign/reports/cohort-access-refresh-20261210.json)

The next verified index snapshot contains 1,295 files across 901 competitions and 4,949 static observations. [Coverage receipt](../benchmarks/campaign/coverage-c24-20261210.json)

## C25 and C26 occupancy perception and camera transfer

C25 executed the perception part of the frozen robotics plan. Normalization plus connected-region shape raised held and stress macro-F1 from 0.64424 and 0.61228 to 0.93506 and 0.93295. Abstentions counted against recall on labeled clips. Persistence alone and shape without normalization did not improve either panel.

C26 kept the weights, thresholds and clip aggregation on 242 CDnet motion clips. Both arms initialized camera backgrounds from the same 128-frame unlabeled prefix. The combined method scored 0.93141 versus a 0.92773 raw control. The shape branch reduced false clears from four to zero and increased false occupancy from 13 to 16. One camera improved, one tied, and one got worse. The consistent transfer gate failed. Both experiments repeated with byte-identical predictions and grades. The idea catalog keeps this method as a scoped experiment suggestion. [Protocol, evidence and reproduction](../benchmarks/campaign/RESULTS.md#c25-and-c26--from-rendered-occupancy-to-real-video-motion)

The verified index now contains 1,353 files across 959 competitions, 5,094 static observations and 151 ranked entries. [Coverage receipt](../benchmarks/campaign/coverage-c26-20261210.json)

## C27 Resumable command and offline demonstration

Added a single contract-to-report command for the registered workflow. It binds the source, contract, evidence and isolation mode. Fit, export verification and grading run in dedicated processes. The macOS run checks source, held target and network restrictions before fitting. The report declares when only process separation was applied.

The C22 Electricity, Spaceship and SMS replays preserved the scores, paired intervals and prediction hashes with nine fits each. Re-running consumed zero fits. A clean Python 3.12 install generated the demo data and reproduced held RMSE 53.20424 with eight fits. The demo retained its linear control. [Protocol, cost and results](../benchmarks/system/RESULTS.md#c27--one-command-from-contract-to-independently-graded-report)

## C28 Matched calendar representation ablation

The two forecast regressions in C23 included a change from boosting to Ridge. The controlled replay matched those predictions and isolated feature effects. Cyclic calendar features improved Ridge on the two original panels. Both paired intervals crossed zero for their effect on boosting. A categorical hour-by-working-day interaction improved the same Ridge control on Capital Bikeshare, I-94 and Seoul. It remained worse than boosting on I-94. The catalog records a cheap candidate and preserves the tree comparison. Fifteen fits yielded identical digests on a repeat, with source, targets and network denied. [Protocol and results](../benchmarks/system/RESULTS.md#c28--isolate-calendar-representation-from-learner-choice)

The verified code index now covers 1,005 competitions with 1,399 files and 5,183 static observations. [Coverage receipt](../benchmarks/campaign/coverage-c28-20261210.json)

## C29 Protected evidence challenger

Added an opt-in policy that preserves the guided shortlist prefix and binds the final candidate to a compatible same-learner control in that prefix. The forecast, text and high-cardinality data profiles propose separate changes. The controlled comparison used nine datasets and two seeds with 126 development fits in each policy.

The two original forecast panels reproduced their guided predictions. The new shortlist changed 16 times and reproduced 11 final prediction sets across all 18 comparisons. Four estimates declined and three improved. Every paired interval included zero, so the promotion gate stayed closed. Seoul showed a separate failure mode. Its cheap hourly profile improved the first-fold score but changed which components could enter the final blend. [C29 results](../benchmarks/system/RESULTS.md#c29--keep-the-guided-challengers-when-screening-a-matched-idea)

The repeat reproduced all 72 prediction hashes. The 21 binary differences in text model files were traced to the process-local stop-word cache. The verified source index now covers 1,071 competitions and 1,465 source files. [Replay receipt](../benchmarks/system/paired-evidence-c29-results.json) · [Coverage receipt](../benchmarks/campaign/coverage-c29-20261210.json)

## C30 External expression-window test for the frozen Tour case

Used the CC0 Roadmap E047 mirror after the competition's original labeled file returned 403. The verified join produced 18,437 labeled autosomal windows. Five chromosome-held folds separated fitting, export verification and independent grading. The median expression cutoff was recomputed from training chromosomes in each fold. Both repetitions produced the same prediction hashes and model hashes.

Fixed shallow boosting improved mean chromosome AUC from 0.90602 to 0.91390 with raw inputs. Appending three symmetric summaries per mark raised boosting to 0.91594 and changed logistic AUC by −0.000002. The added summaries improved 14 chromosomes and reduced AUC on eight. This gives the Tour case an external measured proxy with its original access limitation intact. [Protocol, evidence and reproduction](../benchmarks/campaign/RESULTS.md#c30--expression-windows-on-held-chromosomes)


## C31 External KneeMRI and ranked RSNA solution graphs

Ran 24 matched CPU fits per replay on the Manjaro server. The external test covered 909 exams and a single ACL outcome. No registered contrast passed for both seeds. Pooled AUC was 0.51169 to 0.56025. Two thirds of the positive-negative pairs were cross-fold, and decomposing the pairs explained a reversal in the seed-41 attention comparison. A third replay fixed a truncated sealed-plan hash in the metadata and confirmed exact model exports, forecasts and metrics. The frozen cohort now has nine measured cases and zero official RigorML rankings.

Compared source graphs for ranks 1, 3, 5 and 10. Added four context-gated ideas for weak supervision, partial targets, restricted pooling and inference fallback. The code review and the controlled external measurement have separate evidence. [Protocol, evidence and reproduction](../benchmarks/campaign/RESULTS.md#c31--slice-aggregation-on-external-kneemri-examinations)


## C32 File localization on independently graded repository snapshots

Evaluated the frozen Gemma plan's localization stage on 50 tasks from seven SWE-bench Verified repositories. BM25 recall was 61.00%, latent-semantic fusion reached 68.33%, and replacing context with import neighbors fell to 57.33%. The test used one fixed LSA seed and repository-paired intervals. Neither technique met the promotion rule. The two isolated runs reproduced the prediction and grading receipts. [C32 result](../benchmarks/campaign/RESULTS.md#c32--locate-python-edits-from-a-frozen-repository-snapshot)


## C33 Linux isolation for the single contract workflow

The new explicit Linux backend reproduced exports and resumed Electricity, Spaceship, SMS and Diabetes with zero added fits. Cross-host inspection found one source of portability differences. The capped character vocabulary selected different terms from a shared frequency tie on SMS, even though datasets and recipe IDs matched. Record backend and package versions and validate stability of the selection rule before claiming equivalent refits. [C33 results](../benchmarks/system/RESULTS.md#c33--run-the-complete-workflow-under-linux-isolation)


## C34 Stable ordering at the character feature cap

Verified the same ordered stable vocabulary on Mac and Linux for three fixed text panels. Cross-host maximum probability differences for SMS and Disaster Tweets fell from about 0.026 to at most 1.9 × 10⁻¹². The uncapped panel retained its score. Both capped panels had slightly lower estimates with paired intervals spanning zero. Added an opt-in paired recipe and evidence card. [C34 comparison](../benchmarks/system/RESULTS.md#c34--break-character-vocabulary-ties-deterministically)

The next collection batch checked 120 registered Kaggle contests. The verified index now contains 1,589 files across 1,194 competitions, with 26 independently sourced solution graphs in the detailed audit. [Coverage receipt](../benchmarks/campaign/coverage-c34-20261210.json)


## C35 Shared contract workflow for retrieval

Added a retrieval adapter to the same entry point as tabular, text and forecasting. On SciFact, development selected random-negative reranking and held nDCG@10 rose by 0.04184. On FiQA, development kept the lexical control. The held candidate pool lacked a relevant document for 258 queries. Linux isolation and exact export replay passed, and both completed runs resumed with zero fits. [C35 evaluation](../benchmarks/system/RESULTS.md#c35--one-contract-for-document-retrieval)


## C36 Fixed-depth retrieval candidate pool

Measured TF-IDF, BM25, BGE-small and reciprocal-rank fusion on SciFact, FiQA and ArguAna at 50 candidates per query. The fused list raised FiQA recall from 40.28% to 60.82%. It had lower first-page nDCG than BGE alone on FiQA and ArguAna in the post-hoc comparison. Both dense options passed the registered candidate-stage gate for a workflow comparison. The first grader rejected five unreachable positives in ArguAna. The documented correction preserved the released judgments and predictions. Two isolated ranking runs reproduced the candidate bytes and independent grades. [C36 results](../benchmarks/system/RESULTS.md#c36--compare-candidate-quality-at-the-same-retrieval-depth)

## C37 Match reranking budgets across fixed candidate sources

The shared workflow now accepts an ordered candidate snapshot with validated IDs and a pinned digest. Reran the TF-IDF control, BGE and BM25+BGE fusion on SciFact and FiQA. The fused pipeline advanced to an independent evaluation under the registered gate. Development kept the unmodified BGE and fusion orders in all four cases. Binding extra held-label aliases in the sandbox and resuming produced six unchanged workflow receipts. [C37 results](../benchmarks/system/RESULTS.md#c37--compare-complete-retrieval-workflows-at-fixed-depth)

Rebuilt the verified source index at 1,806 files and 1,408 competitions. The registered Kaggle pass visited 3,271 listings and captured 1,357 eligible notebook or script snapshots. Four new Optiver graphs cover two competitions and three new catalog cards specify transfer experiments. The author report and repository anchors distinguish safe sources of observable context from assumptions about future rows, peer arrivals or delayed labels. [Coverage](../benchmarks/campaign/coverage-c37-20261210.json) · [Optiver audit](../benchmarks/campaign/OPTIVER-SOLUTION-GRAPHS.md)

## C38 Bind primary studies to task profiles and measure one MLE-bench transfer

The catalog now links 19 reviewed papers to 42 ideas. Sealed workflows record a capability-filtered paper shortlist. Crossref discovery generates metadata leads for uncovered topics. The catalog hashes the resolved analyses alongside the ranked solution evidence. [Paper lookup](../benchmarks/campaign/IDEA-LOOKUP.md#find-and-audit-scientific-papers)

Inventory confirmed the exact MLE-bench v1 split of 75 tasks. The Spooky Author Identification preparation reproduced all four upstream checksums. Three isolated seed runs picked among binary logits, TF-IDF and a supervised NB log-ratio adaptation. The official grader scored 0.44091, 0.40848 and 0.40848 log loss. The bronze cutoff is 0.29381. The replay matched all three frozen submissions and development choices exactly. [Benchmark protocol and results](../benchmarks/campaign/MLE-BENCH.md)

## C39 Separate probability quality and execution in the market track

On six held days each for BTCUSDT and DOGEUSDT, trade-flow features improved BTC RMSE from 5.04297 to 5.03869 bps and worsened DOGE RMSE from 7.67210 to 7.67706 bps. All four spot arms lost after the headline simulated costs. The quote midpoint was a strong baseline on 35 held Kalshi markets. Recalibration changed log loss from 0.59292 to 0.58517, while adding quote context raised it to 0.59392. Both binary probability exports repeated exactly. [Predefined contracts and results](../benchmarks/system/MARKET-REPLAY.md)

Four market papers and three hypotheses entered the scientific evidence index. A second official MLE-bench task reproduced the upstream Leaf Classification checksums. The linear control won all three development selections and achieved 0.06297 held log loss versus a 0.01526 bronze cutoff. All repeated submissions matched their original hashes. [Leaf evaluation](../benchmarks/campaign/MLE-BENCH.md#leaf-classification-descriptor-transfer)

## C40 Recover the Airline S6E10 train population

A pinned public mirror matches the official CSV names and byte lengths. The planned ordinal-representation experiment now uses the competition train mirror. On 174,909 held rows the ordered and categorical arms achieved 0.957267 and 0.957344 AUC. The development rule retained the ordered arm. Eight recorded fits and one full-data export were independently repeated with exact model and prediction hashes. The 299,844 test predictions remain ungraded by the host. A reproduced checkpoint error led to a regression test for JSON fit artifacts in the shared budget ledger. [C40 experiment](../benchmarks/campaign/RESULTS.md#c40-airline-satisfaction-on-the-recovered-competition-training-mirror)

Checked all ten final reference placements and indexed six code-anchored decisions from the winner. The graph comparison yielded two testable developments beyond the frozen plan, class-conditional likelihood modeling and fit-excluded aligned logit stacking. [Solution graph](../benchmarks/campaign/AIRLINE-SOLUTION-GRAPH.md)

## C41 Compare conditional tabular likelihood with a second booster

Implemented binned naive Bayes and tree-augmented naive Bayes as CPU alternatives to the class-conditional scoring branch in the Airline winner graph. Matched each booster-plus-likelihood blend with a two-booster control on eight panels across four families. The conditional blend lost 0.00656 and 0.00594 AUC on Airline. Zero confirmation families passed the two-repeat gate, and three confirmation panels had credible declines. Group resampling preserved the conclusions for sources with repeated feature rows. Repeated isolated fits reproduced all 32 model files and eight prediction files. The catalog now links the observed negative transfer, pinned competition code and two primary research sources. [C41 protocol and results](../benchmarks/campaign/RESULTS.md#c41--test-class-conditional-likelihood-as-an-alternative-ensemble-member)

## C42 Verify a binary OOF stacking policy in the sealed workflow

Added an opt-in logit stack with class and row alignment checks, fit-excluded fold receipts, matched probability and logit means, and a hard fit-attempt budget. Three identical refitted members serve all configurations. The main eight-panel comparison found one passing confirmation family, Phoneme. The held Electricity effect reversed across origins and one comparison regressed credibly. A separate diagnostic found that the best OOF-selected Extra Trees member beat the stack on both Phoneme held panels. The stack stays opt-in. The chronological workflow also resumed with zero new fits and an unchanged evaluation receipt. [C42 evidence](../benchmarks/campaign/RESULTS.md#c42--evaluate-oof-logit-stacking-against-two-fixed-means)

## C52 Recover source code dependencies at competition scale

Scanned 3,582 pinned source records and built partial graphs for 476 records in 414 contests. Of these, 233 files in 214 contests show a dependency between distinct methods. Independently mapped 3,506 edge endpoints to exact AST calls and verified the source digests. Both databases replayed byte-for-byte. The bundled search withholds held-contest code by scope, URL and digest.

Reviewed the ranked American Express, IceCube and PlantTraits pipelines against original team reports and pinned code. The resulting index has 79 reviewed solution graphs in 22 evaluation scopes. Linked notebooks and repositories retain the identity of the citing team separately from the source attribution. Kaggle capped additional notebook requests with HTTP 429. GitHub capture remained available. [Measurements and locators](../benchmarks/campaign/reports/code-flow-c52.json)

## C53 Increase graph coverage and link materialized outputs between scripts

Captured source code from 332 additional contest and repository pairs. On the resulting 5,992 pinned source records, following explicit PyTorch fields and functional calls increased partial graph coverage from 606 to 721 records. The index gained 26 candidate file I/O handoffs. The SQL builds reproduced byte-for-byte, and 6,900 source locations matched exact parsed calls. A local author-text rule experiment had sparse coverage and incorrect attribution in its initial pass.

Reviewed six original ranked solutions across five competitions. Two Google Universal Image Embedding pipelines shared a smaller backbone learning rate and differed in final fine-tuning. The new review queue links 104 remaining entries to cited code graphs with dependencies between distinct methods. [Coverage, run receipts and source anchors](../benchmarks/campaign/reports/code-flow-c53.json)

## C54 Trace Keras branches and training declarations

On the same 5,992 pinned source records, extending the analyzer to Keras increased partial graph coverage from 721 to 944. Traceable constructs now include functional branches, application inputs and outputs, sequential layer declarations, and optimizer, loss and callback bindings to fit. A database regression covers distinct losses declared at one source call. The expanded corpus contains 1,016 partial graphs across 654 contests and 997 distinct source digests. Independent checks matched 16,080 edge endpoints to exact AST calls. The code, handoff and joined indexes replayed byte-for-byte.

Reviewed seven previously pending ranked solutions and added a fit-only categorical embedding hypothesis tied to the Rossmann team's chronological and shuffled paper comparisons. The paper's metric and populations are recorded independently from the contest. [Source provenance, audits and result counts](../benchmarks/campaign/reports/code-flow-c54.json)

## C55 Expand source depth and review a complete runtime-ranking top ten

The matched-source run increased graphs from 1,016 to 1,244 across the same 6,469 pinned files. The new dependencies cover tabular inputs, declared cross-validation and scoring of tracked predictions. A deeper capture of pinned repositories supplied 1,634 more source files. Expanded coverage was 1,473 source graphs across 751 competitions, including 1,437 distinct file digests. The build rechecked 21,180 source coordinates and replayed all three indexes byte-for-byte. The targeted notebook batch stopped on HTTP 403. [Coverage and source receipts](../benchmarks/campaign/reports/code-flow-c55.json)

Reviewed places 1 through 10 in Google Fast or Slow and registered a matched comparison of ranking objectives. The evidence catalogue now contains 102 ranked solution graphs across 34 scopes. The local review backlog has 3,760 pending entries, including 254 with an exact citation to a source graph containing dependencies between distinct methods. [Ten diagrams and paper comparison](../benchmarks/campaign/RUNTIME-RANKED-GRAPHS.md)

## C56 Trace image preparation and expand three ranked cohorts

Torchvision and Albumentations declarations now distinguish ordered components from stochastic choices. Tracked sequential model fields and vision transforms connect to their calls. On the fixed C55 panel, this increased coverage from 1,473 to 1,673 graphs. Expanding pinned repository depth and retrying captures added 3,311 file receipts. The resulting index has 2,166 partial source graphs over 790 contests, including 2,067 distinct file digests. All three builds replayed byte-for-byte, and 42,372 edge locations were checked against parsed source. Two scopes remained capped by their file-byte budget. [Counts and capture recoveries](../benchmarks/campaign/reports/code-flow-c56.json)

Reviewed 19 ranked solutions across Sleep States, Feedback Prize and Categorical Encoding. The index now has 121 ranked graphs in 37 scopes. The comparison cards register fixed-proposal event decoding and matched contiguous masking. Both still require measured transfer. The local review queue contains 3,741 pending positions, including 354 linked to source graphs with cross-method dependencies. [Solution diagrams and paper analysis](../benchmarks/campaign/EVENT-TEXT-TABULAR-RANKED-GRAPHS.md)

## C57 Package the research index and verify it through sealed workflows

The published snapshot went from 56,573,952 SQLite bytes to 6,112,592 gzip bytes. Repeated packing reproduced the gzip digest and unpacking reproduced the SQLite bytes. Seven query outputs matched the uncompressed index. The median for a local coverage command was 0.149 seconds on SQLite and 0.249 seconds with local decompression. Workflows froze raw SQLite bytes before fit, so run receipts refer to the same database digest across encodings. [Bundle sizes, hashes and query checks](../benchmarks/campaign/reports/index-bundle-c57.json)

On independent local chronological bike and grouped sentiment holdouts, the uninterrupted raw-index arm and the interrupted gzip-index arm matched their saved predictions, research references, model selection and grader identities. The macOS sandbox probes verified restrictions for held files and network access. The text estimator files had process-dependent joblib hashes. A diagnostic on in-memory copies isolated the fitted vectorizer's stop-word cache identifier. The stored exports in each run passed exact prediction replay. [Two-family workflow receipts](../benchmarks/campaign/reports/index-bundle-c57.json)

## C58 Evaluate ranking transfer and document the OTTO top ten

The two local panels compare pointwise MSE with pairwise hinge and ListMLE at two training widths and three seeds. Both ranking objectives clear the simultaneous paired intervals against the matched control at both widths. The pairwise gain at width 24 is +0.05447 nDCG@10 on SciFact and +0.04285 on chronological Seoul Bike. Three fits reproduce all 36 parameter, prediction and sampler hashes. An initial report serialization error was corrected and the two complete evaluations match. The finding is tied to the measured panels and reranking quality. [Protocol, results and reproduction](../benchmarks/campaign/RUNTIME-RANKED-GRAPHS.md#c58-measured-transfer-to-text-retrieval-and-time-of-day-ranking)

Ten new OTTO graphs cover all final top-ten placements, with 47 dependencies and three pinned code anchors from the third-place member branch. The matched-budget candidate allocation idea is registered. Author measurements and our local comparisons are indexed independently. [OTTO graphs and comparison hypotheses](../benchmarks/campaign/OTTO-RANKED-GRAPHS.md)

## C59 Bundle provenance at contest scale and review the ECG Digitization top ten

The local author catalogue now contributes portable review data for 2,480 final team places across 538 competitions. The snapshot links 2,478 original posts to document coordinates, including 1,857 with connected document structure and 426 with an exact code graph citation. Two missing openers are represented explicitly. The existing restricted-contest filter excludes 17 links. Original writeup text is read locally to verify digests and stays outside the bundle. The embedded and external-catalogue queues match. Rebuilding and packing the index reproduced the bytes, and replay checked all 16,743 coordinates. [Source and query audit](../benchmarks/campaign/reports/portable-writeup-review-c59.json)

Examined all ten final ECG Digitization positions. The index adds 52 pipeline nodes, 46 dependencies, three pinned code anchors and 24 method guides. The crossing-supervision paper adds a matched research hypothesis with both gains and region-specific deterioration. A second hypothesis isolates one-pass raster resampling under identical geometric maps. The combined backlog has 3,721 pending places, including 347 with code edges between distinct methods. [Ten diagrams and methods](../benchmarks/campaign/ECG-RANKED-GRAPHS.md) · [Coverage](../benchmarks/campaign/research-index-coverage-20261210.json)

## C60 Separate resource coverage from dispatch optimization

The Kaggriculture simulator confirmed 70/96 wins with five crops versus 48/96 with three under both dispatch rules. Joint assignment improved bank margins but changed no outcomes. The selected policy still lost all 24 games against the strongest held opponent. Independent replay reproduced the 192 development and 384 confirmation games. These results apply to the scripted league. The official rank remains unknown. [Protocol and traces](../benchmarks/campaign/KAGGRICULTURE-RANKED-GRAPHS.md)

Five ranked graphs add 18 dependencies. Replay label correction and function-preserving growth remain open hypotheses. Rebuilding the portable database twice reproduced its raw and packed hashes. Both the portable and extended review queues agreed with the independent primary catalogue. [Index coverage](../benchmarks/campaign/research-index-coverage-20261210.json)

## C61 Compare the original planner, current planner and retrieval

The frozen local Qwen3 1.7B chooser made 48 rotated choices before training. Across 24 sealed runs, 190 fits took 56.1 summed fit-process seconds. Both revised arms reached 99.65% mean vehicle accuracy versus 92.59% with the original instructions. Comment AP gains were small with intervals spanning zero. The index produced identical comment forecasts to the current instructions and raised hourly RMSE by 0.884 on one reused time split. Only one new family cleared both seeds. The rule required two. Retain the default. This measures a constrained decision with fixed implementations. Full agent performance remains open. [Planning protocol and results](../benchmarks/system/SKILL-CHOICE.md)

## C62 Test a retrieved text method outside the original menu

The NB log-ratio card retrieved for comments prompted 18 fits with exact export replay in 17.79 summed recipe seconds. The comment target digests match C61. Against binary features the two sentiment gains were +0.02400 and +0.01185 F1, while spam effects changed sign. Only the first sentiment comparison against binary cleared its paired interval. Keep the candidate experimental. Regrading C61 and C62 from the saved predictions reproduced all 36 paired contrasts. [Text outcomes](../benchmarks/system/text-weight-c62-results.json) · [Index follow-up](../benchmarks/campaign/RESEARCH-INDEX.md#add-measured-outcomes-to-a-separate-index)

The [cohort audit](../benchmarks/campaign/reports/cohort-evidence-c62.json) checks the ten blind brief and plan bindings and their measurement scopes. It records no verified official rankings.

## C63 Check sensitivity to balanced menu orders

The [144 additional choice records](../benchmarks/system/choice-order-c63-votes.jsonl) cover three additional balanced orders, 928,518 input tokens and 77.49 local inference seconds. Two of nine decisions kept the same winner across all four arrangements. The original instructions chose trees on vehicles in all three new arrangements. [Per-arm choices](../benchmarks/system/choice-order-c63-results.json)

## C64 Measure the effect of those choices

All 32 matched arms completed within 252 of 256 fits and 79.06 summed fit-process seconds. C61 prediction hashes matched for each overlapping recipe. The vehicle gain became a tie, comment gains reversed and the energy interaction remained weaker than cyclic Ridge. No task had strict indexed wins over the original across all four designs. This reuses the C61 labels and changes no defaults. [Sensitivity table and receipts](../benchmarks/system/SKILL-CHOICE.md#c63-and-c64-does-the-ordering-matter)

## C65 Transfer balanced proposals to three new datasets

The four policies used 274 fits in 24 isolated runs. The 144 proposal scores took 35.35 seconds in addition to 135.87 summed fit-process seconds. Balanced proposals improved question accuracy over a single cycle, tied the profile router there and on CO, and lost to the router on one ring-count panel. No family cleared the registered primary rule. The current defaults stand. Development replay reproduced all 24 selections. Two text variants produced virtually identical probabilities and the calendar tree lost on later observations despite winning all three folds. [Results and reproduction](../benchmarks/system/BALLOT.md)

The separate seed-42 smoke test ran local inference through export and grading in one command, using 12 fits. A second invocation reproduced the original summary. Its result is excluded from the C65 comparison. [Example run](../benchmarks/system/ballot-example-result.json)

## C66 Compare first-fold diversity on four datasets

All 18 runs and 240 fits completed. The filter changed the board shortlist on both seeds. The nine pairs of held forecasts matched exactly. Keep the experimental flag off by default. [Split definitions, forecasts and cost](../benchmarks/system/DISTINCT.md)

## C67 Measure equal pairs against the actual selected ensemble

Reused the registered C66 development forecasts and refit two changed pairs with four additional fits. Seven ties, two additional correct SST-2 answers on one seed, and a 2.453 RMSE deterioration on the 2014 PM2.5 window. Removing the earliest validation fold reversed the latter development gain. The read-only audit now reports that sensitivity. The panels had prior exposure. [Choices and paired intervals](../benchmarks/system/subsets-c67-results.json)

## C68 Transfer the fold-sensitivity test

The [registered comparison](../benchmarks/system/STABILITY.md) completed 144 shared fits and 36 exports on twelve panels from six new datasets. Replaying all panels reproduced the frozen reports. Per-group losses independently reproduced the grades and paired intervals. The stability veto prevented a regression on Jena 2016, rejected gains on banknotes and Jena 2015, and missed a regression on household power. Keep it diagnostic.

## C69 Verify the ten-case scorecard

The [scorecard](../benchmarks/campaign/SCORECARD.md) was rebuilt from the deadline cohort and the sealed plan and measurement receipts. Two local test files passed SHA256, schema, ordered ID and probability checks over 299,984 fraud and 299,844 airline rows. The access flags refer to the December 10 snapshot. All ten official ranks remain unverified.

## C70 Validate at the forecast horizon

All [16 daily panels](../benchmarks/system/ORIGINS.md) completed 480 fits. All model and CSV replays matched. Repeating the run produced the same report hash. Seasonal validation improved birth forecasts and worsened bridge forecasts. Matching input distributions always chose the same seasonal schedule. Neither primary comparison met the promotion rule.

## C71 Fit a seasonal forecast weight

The [exploratory annual correction](../benchmarks/system/anchor-c71-results.json) reused the C70 predictions after inspection. Recent weights improved three series and worsened temperature. Combined-window weights improved only electricity and bridge traffic. The annual control alone still won on electricity. Replaying the experiment reproduced all 16 frozen choices and losses. Keep the correction opt-in pending new sources.

## C72 Test annual weighting on new sources

The [transfer protocol](../benchmarks/system/anchor-c72.json) ran unchanged on 16 further origins with 480 shared fits. All choices were frozen before grading. The recent weight lowered pooled RMSE on river discharge, tied on sunspots, and raised error on Wikipedia views and Bitcoin transaction counts. Three of eight changed forecasts improved. No source passed the positive lower bound requirement and one had a negative upper bound. [Receipts and losses](../benchmarks/system/transfer-c72/results.json) support keeping the optional export disabled by default.

## C73 Select and refit mixed numeric and text models

[Random Acts of Pizza](../benchmarks/campaign/PIZZA.md) used 60 fits across three seeds. All three group partitions selected the word representation and produced identical submission bytes. The paired AUC difference against metadata was +.03497 with interval [.00618, .06030]. The independent rank-sum check reproduced all six outputs for each seed. The official MLE-bench grader assigned Bronze. The original Kaggle contest awarded no medals.

## C74 Reconcile the MLE-bench pilots

The [coverage audit](../benchmarks/campaign/reports/mle-progress-c74.json) matched six task graders, six board snapshots and 18 threshold evaluations to the pinned checkout. Three tasks passed medal thresholds at all seeds. The remaining 69 unmeasured tasks stay in the inventory.

## C75 Expose measured effects during research

The [context lookup](../benchmarks/campaign/RESEARCH-INDEX.md#search-while-planning-a-task) joins seven comparison records to method queries. It preserves matched controls, study scope, missing capabilities and source hashes. The observed effects inform future experiments. No improvement from using the lookup itself has been established.

## C76 — 2026-12-12 15:53 MSK — From a predictable midpoint to a delayed crossing

**PLANNED.** The C39 spot proxy used prints. A received quote permits a stronger test. On BTCUSDT and ETHUSDT Binance futures use the first UTC day of each month Jan 2024–Apr 2025, separately per asset. One decision every 12 s after 60 s warmup. Train Jan–Apr, expand by one whole day for each May–Aug development day, lock before the final eight dates. No adaptation on held data. The Jan 2025 BTC file was checked for schema and clock quality before registration. No held forecast or PnL inspected.

- On the same features and days, compare zero, return history ridge, + queue imbalance, + normalized best-quote event flow, and a shallow histogram regressor. Test if adding queue and then flow reduces future midpoint RMSE. 2 s primary, 10 s secondary. Compare by date, never count ticks as independent replications.
- For the same tree learner contrast a current-to-future mid forecast with predicting the change between entry and exit midpoints after a 50 ms delay on both legs. Expect less overtrading. Keep a fixed entry rule using the observed spread and a 0.5 bp safety margin. Compare immediate observed quotes, 50 and 300 ms on identical intentions. Charge crossing and 2 bp per side as the main cost scenario, 0 and 5 as sensitivities. These are assumptions. Report break-even costs, missing exits, depth failures and path drawdown. No passive fills. Test 0.001 BTC / 0.01 ETH, stress at 10x. No trading account access.
- Select forecast by development MSE and trading policy separately by development net per scheduled decision, including staying flat. Require positive complete PnL on at least 3 of 4 development dates and in aggregate at both delays. Withhold an edge claim unless both assets improve with a positive lower bound across paired held dates and no missing exits. Treat even a pass as exploratory on sparse first-of-month samples. Max 110 fits total, fixed seed, no tuning. Stop on invalid causal inputs or replay mismatch. Review the archived solutions as hypotheses only.

**C76 COMPLETED.** 41,146,361 L1 updates, 100 fits, 16.68 s fit process. Exact export replay and a second run succeeded. Primary 2 s RMSE fell from 1.01233 to 0.98282 bps on BTC and 1.47502 to 1.44110 on ETH with the queue representation. Flow changed that to 0.98272 and 1.44143. Development chose flow on BTC and the delayed tree on ETH. All four policy selections stayed flat. No model exceeded the 2 bp per side plus observed spread and 0.5 bp hurdle. The delayed target did not rescue this. In a separate zero-fee sensitivity BTC 2 s flow averaged 0.451 bps after crossing at 50 ms, below a 4 bp round trip. ETH at that rule had missing exits. No evidence of executable net profit. Follow up by measuring the forecast/intent/crossing gap with fixed actions and a held-date bootstrap.

## C77 — 2026-12-12 16:03 MSK — Multi-series direct versus recursive paths

**PLANNED.** The daily C70–72 seasonal gains failed to generalize. Test sharing across series of the same frequency on the entire Hourly (414), Weekly (359) and Daily (4,227) partitions of M4. Use only the training files and three trailing disjoint validation horizons for selection. One final evaluation per series on the published test file. No test fine tuning. Compare against last value and the M4 seasonal lag, then the original winning submission 118 as a post-freeze reference on aligned IDs. The 5,000 series are a subset, with no competition rank claim.

- Fit one normalized direct multi-output ridge per frequency, versus a single-step ridge rolled forward. Both see the same training origins. Combine equally as in the direct/recursive idea from M5. Separately test a pooled multi-resolution representation and a nonlinear randomized-tree learner. All hyperparameters fixed. Retain the seasonal and constant controls. Include a weekly-repeat candidate for daily series. Compare by unweighted mean series MASE at official m=24/1/1. Aggregate per frequency, then also give the equal-series result. Calculate paired intervals by series, acknowledging dependence.
- Hypothesis: the pooled direct model beats seasonal naive on hourly. The pair improves over direct if recursion errors are complementary. The frequency-level minimum validation MASE among singles and fixed mixtures should improve over the seasonal control. Require positive lower bounds in at least two frequencies and no significant harm to make a transfer claim. Forecast ledgers and exact replay required. 48 fits with 4 restart slots. Treat generalization outside M4 as untested. No checkpoint pretraining.

C77 pre-fit check found one constant prefix on the first Daily validation cutoff. Its MASE is undefined. Retain the forecast, omit undefined denominators from that fold for every arm equally, report counts, and require valid scales for every final test row. One shared training window grid per fold, targets standardized by the input window only and clipped at ±8 standardized units. Compare direct/recursive pair, plus an equal triple of direct, pooled and forest. A trailing weekly-repeat baseline applies only when its configured cycle differs from the MASE period.

**C77 COMPLETED.** 48 fits in a 37.48 s fit subprocess. Exact bundle and CSV replay passed. The selector retained lag 24 on Hourly (1.1932), picked direct on Weekly (2.4850 versus 2.7773), and persisted on Daily (3.2784). Direct only reached 1.3278 hourly but would have lowered Daily to 3.1551. Equal direct/recursive was worse than direct in all three groups. The seasonal promotion condition cannot pass with two unchanged groups. Regrading the archived submission 118 on the same IDs gives 0.8930, 2.3559 and 3.4463 respectively. These are retrospective MASE comparisons, not official ranks. Investigate horizon-specific corrections to seasonal shapes. Keep the original result frozen.

## C78 — 2026-12-12 — Hourly shape, scale and delayed validation

**PLANNED.** The hourly C77 deficit suggests that level normalization alone loses relevant daily and weekly phase. Predict deviations from lag 24 using a single horizon-conditioned histogram model. Test 24-hour anchors alone versus adding 168- and 336-hour analogues, then a fixed mean. Compare with daily persistence, weekly persistence and their simple average. Fit and export the best mean validation MASE choice using three earlier 48-hour cutoffs. No post-test reweighting. Use identical input windows and anchor denominators for both learned variants. At most 8 fits plus 2 recovery attempts per group. Hourly M4 is explicitly post-inspection. For a transfer test, freeze the same method on ETTh1 and ETTh2 with seven columns each, testing the last 8 disjoint 48 h origins. No fitting on these eight horizons. Refresh only observed context. Compare daily persistence with selection on equal series/origins, group errors by time across both transformers. No universal promotion from a single family. Stop on any missing observation, gap or replay mismatch.

**C78 COMPLETED.** 24 fits in a 62.53 s subprocess. Validation chose the weekly variant on M4 Hourly and ETTh1, and the local variant on ETTh2. MASE moved from 1.1932 to 0.7804, 0.9562 to 0.8496 and 1.0672 to 0.8986 respectively. A raw prior-week copy lost on all three. This is post-inspection on M4 and a short transfer test on two related transformers. It supports conditioning a forecast on multiple periods, with no evidence about trading costs.

## C79 — 2026-12-12 — Receipt-aligned cross-asset forecasts and realized risk

**PLANNED.** Use the 16 previously inspected BTC and ETH futures dates for training, with the last four as one chronological development window. Freeze before testing the eight first-of-month UTC dates May–Dec 2025 on the same pair. Information is joined by receipt cutoff, never by next tick. Measure (a) two-second midpoint changes on the C76 grid and (b) the next minute's realized volatility from five non-overlapping 12-second log returns on a one-minute grid. Compare a fixed histogram regressor using own features with adding the other asset on the same complete rows. Include zero return and last realized volatility, and a matched price and queue ablation for transfer. Past 1, 5 and 15 minute volatility use only that day's observations. Choose forecast by validation RMSE, never by test.

A plausible mechanism is common market pressure affecting both books. Require positive lower paired 95% date-bootstrap differences on both assets per target before recommending cross-asset features. Also report two-sided costs on the exact same lower-threshold intentions at 50 ms and 300 ms, beside fee-aware actions. Unobservable exits invalidate portfolio PnL. Stay offline. Budget 24 fits plus four recovery attempts. Do not select or advertise a trading policy from this diagnostic.

**C79 COMPLETED.** 24 fits in a 14.05 s fit subprocess. Adding queue features reduced two-second forecast error on all eight new dates for both assets. Other-book information improved pooled two-second RMSE by 0.00103 bps on BTC and 0.00154 on ETH. Only the latter had a positive lower bound. Neither risk comparison supported a general cross-book gain. Validation-selected risk errors improved on last-minute realized volatility on every held date. With modeled fees the policy produced no orders. BTC's 1,731 lower-hurdle actions averaged +0.500 bp at 50 ms before fees, −3.500 after fees. ETH had 17 unpriced exits. Exclude incomplete outcomes from profitability claims. [Report](../benchmarks/system/TEMPORAL.md)

**C76–79 verification.** Repeating each run reused every fit. Independent checks matched exported models, forecast rows, benchmark IDs, MASE, quote-side selection, resolved counts and cashflows. The original C77 audit counted one floating-point tie as a daily win. The saved comparison now treats differences within relative 1e-12 and absolute 1e-14 as ties. No models or scores changed. The history-only interface reproduced all 5,000 C77 series, all 414 C78 Hourly paths, plus eight example market forecasts from the raw tapes.

**Integration verification.** The clean four-study replay repeated 196 fitted models and reproduced the stored panels and individual errors. The search interface now separates measured trial cards from source reviews. The additional binary ledger audit matched a hand-worked two-sided example including a partial execution and an unfilled request. No real binary fills were used to validate the new code. No trading account was accessed.

## C80 · 2026-12-13 · Confidence, representation and refit reuse

**PLANNED.** On the previously inspected MLE-bench v1 Leaf and Spooky populations, separate the effect of confidence from the effect of a different probability model. The same seeds previously selected a single deterministic Leaf export three times. Test whether sharing deterministic full refits saves work without changing a single exported probability. No new leaderboard submission. Preserve C38, C39 and C74.

- Compare standardized multinomial logistic regression (C=20) to shrinkage LDA on the same numeric descriptors. For text compare the existing binary word/character TF-IDF logistic model (C=4) to multinomial NB (alpha=0.1) on the same binary counts before TF-IDF. NB is a bundled representation and learner change. Fit preprocessing within the training partition.
- For each model test one bounded positive inverse temperature in [0.01, 8] learned by log loss. For each of 41, 42, 43 use five stratified folds, grouping normalized text. Hold the first fold for model selection, the second for scaling and the remaining three for fitting. Freeze the raw or scaled choice, or the equal mean of both scaled models, by minimum selection loss. Retain raw logistic unless improvement exceeds 0.001. No other tuning.
- Full refits use the same deterministic configuration for each seed. Run two development fits per seed plus two shared full fits, eight estimators per task and six scalar calibrations. Verify reuse against a separate run with identical development and six unshared full fits. Keep test targets, historical results and the network outside fitting. Freeze all selections and predictions for both tasks before opening any new grades. Report raw and scaled controls, blends, all three choices, loss, accuracy, paired row intervals, thresholds and reference positions. Preserve all failures.
- Expect the control scaler to improve confidence-sensitive loss without changing its class decisions. Compare the selected recipe to the matched raw logistic and to each archived seed. A positive transfer signal requires lower loss on both tasks for all seeds and a positive lower bound for each task on the mean paired per-row improvement over seeds versus raw logistic. Resample rows 2,000 times with seed 80. The repeated test populations, small Leaf sample and possible text dependence limit interpretation. Keep this track opt-in pending fresh confirmation.
- [Leaf contract](../benchmarks/campaign/tasks/mle-leaf-c80.json) · [Spooky contract](../benchmarks/campaign/tasks/mle-spooky-c80.json) · [Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) · [Covariance shrinkage](https://scikit-learn.org/1.7/modules/lda_qda.html) · [Multinomial NB](https://scikit-learn.org/1.7/modules/naive_bayes.html)

**C80 COMPLETED · failed joint transfer.** On Spooky, all three choices were calibrated mixtures (0.35925, 0.35488, 0.35531). Mean loss reduction from the raw logistic control was 0.05201 [0.04325, 0.06124]. On Leaf the choices scored 0.36408, 0.04890 and 0.05294 against 0.06297. Mean reduction was −0.09234 [−0.36039, 0.05490]. The first choice had just one classification error but very large log loss. Rescaling logistic alone improved all six point estimates without changing accuracy. The lower bound was positive only on Spooky. No new reference medal.

Both full schedules reproduced all 36 forecast files exactly. Each used six development fits. Sharing two deterministic refits instead of repeating six reduced total training attempts from 24 to 16. Estimator time fell from 51.81 s to 31.33 s across the two tasks on this host. Timing includes shared preprocessing and artifact writes, excludes the six scalar optimizations per task and process startup. Next test an explicit bound on the cost of a new predictor's low-confidence tail against a fixed baseline. [C80 receipt](../benchmarks/campaign/reports/mle-probability-c80.json)

## C81 · 2026-12-13 · Guarding against an overconfident mistake

**PLANNED.** On six tasks outside C80, reuse its two learners, selection rule and seeds without tuning. Average the three selected probability vectors. Test a per-class floor equal to half the baseline probability. Redistribute the remaining mass proportionally to the proposal on unconstrained classes. The output must match an already feasible proposal. This limits each row's excess log loss to ln(2) against a valid baseline. It cannot guarantee a positive mean gain. Expect fewer large losses than the unguarded proposal, at the possible cost of smaller gains.

- [Fixed protocol and file hashes](../benchmarks/system/probability-transfer-c81.json). Use the first of five stratified outer folds (seed 81), grouping identical numeric feature vectors if repeated, for [Digits, Wine](https://scikit-learn.org/1.7/datasets/toy_dataset.html) and [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset). Preserve source train/test splits for the six coarse [TREC question classes](https://cogcomp.seas.upenn.edu/Data/QA/QC/) and the separate rec.* and sci.* four-class panels of [20 Newsgroups](https://scikit-learn.org/1.7/datasets/real_world.html#the-20-newsgroups-text-dataset). Strip headers, footers and quotes on the latter two, drop blank text and remove test rows matching normalized training text. Group repeated inputs. Treat the two newsgroup panels as related. One split per case.
- Use eight estimator fits and six scalar calibrations per task. Check exported predictions by a fresh process, with sources and answers masked. Freeze all six before scoring. Report raw logistic, mean calibrated logistic, each selected seed, their mean, fixed half blend with baseline, and the guarded mean. Compare log loss, accuracy, paired gain, largest row loss increase and fraction changed. Pair by input unit with 2,000 bootstrap draws per task (seed 81). Promote only for lower guarded loss than raw logistic on at least four tasks, a positive 95% lower bound in at least one task of each modality and no task with negative upper bound. Also report whether guarding itself helped against the mean and fixed half blend. No selection using these grades.

**C81 COMPLETED.** 48 estimator fits (51.86 s in fit attempts) and 36 scalar calibrations. Fresh process reload reproduced all forecasts. Of 6,661 held rows, TREC contributed 489 after excluding 11 repeated questions. Both the unguarded mean and the guarded model beat logistic on Digits, Wine, TREC and both related news panels. Each of those five paired intervals excluded zero. Dry Bean tied. The registered transfer criterion against logistic passed. Guarding increased average loss on all five non-tied tests, despite capping the worst increase from 3.386 to 0.693 on the recreation panel. Use the mean when optimizing average loss. Offer the guard only for an explicit per-row constraint.

**Numerical audit.** The first tally compared raw differences to zero and counted a Dry Bean gain of 6.27e−20. All three seeds had selected the same control. Corrected the count using a tolerance of max(1e−14, 1e−12 × control loss). The frozen forecasts, metrics, intervals and pass/fail decision matched the initial report exactly. [C81 receipt](../benchmarks/system/probability-transfer-results-c81.json)

## C82 · 2026-12-13 · Local context and template overlap in document regression

**PLANNED.** The pinned [benchmark split](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/competitions/denoising-dirty-documents/prepare.py) has 115 training inputs but just 36 byte-distinct decoded clean pages. Group those copies for model selection. Measure the overlap effect using a one-nearest-neighbor diagnostic on training data alone, comparing a seeded row split to held clean-page groups. For the actual prediction compare an analytic local paper estimate, a local residual CNN fed raw intensity and the same model with a smoothed illumination channel. The working hypothesis is that local paper intensity explains changes in the dirty-to-clean mapping. This adapts the [residual prediction idea](https://arxiv.org/abs/1608.03981) to a small CPU network.

- [Source hashes](../benchmarks/campaign/tasks/mle-documents-c82.json) and [training protocol](../benchmarks/campaign/tasks/documents-study-c82.json). The training archives come from a public mirror. A dataset search surfaced project titles. No competitor implementation, model, or answer file supplies a prediction. Use the official preparer, verify both published CSV checksums and the board pointer. No page-identity feature, coordinate feature or test-time template lookup. Treat this as a local pilot.
- GroupShuffleSplit by clean page with seeds 41–43, two matched fits per split. Shared 12 × 32 × 32 crops and 1,200 updates each. Five 3 × 3 convolutions, 16 channels, squared error on valid centers, AdamW and a cosine learning rate. Fix by global validation RMSE, then refit only the selected learner per seed. At most nine fits. Restrict test inputs, sources, hidden answers, network and leaderboard during fitting. Verify predictions after reloading in a fresh process. Freeze all three before grading.
- Report all development arms, analytic control versus selected on the same held pixels, official scores and local reference tiers. Require positive per-seed improvements and positive lower paired 95% bounds over independent target templates against the analytic control. Audit target duplication with training only after predictions are fixed. Any seen-template result has limited scope. No claim about unseen-page generalization from an overlapping test panel.

**C82 COMPLETED.** The extra illumination channel increased grouped validation RMSE in all three splits. The raw residual CNN was selected each time. Nine fits used 89.26 s. All four prediction vectors reproduced exactly and the official grader agreed with an independent RMSE computation. Control 0.05230, selected 0.02562, 0.02497, 0.02410, each below the archived silver threshold 0.02609. All 29 test pages have a decoded clean template present in training. In the training-only diagnostic, a nearest neighbor matched 19, 23 and 23 of 23 randomly held examples but zero across the grouped partitions. Distinct test templates number 21. The grade does not establish performance on novel templates. [C82 receipt](../benchmarks/campaign/reports/mle-documents-c82.json)

## C83 · 2026-12-13 · Out-of-fold performance on disjoint source templates

**PLANNED.** Freeze the C82 raw CNN and analytic control. Group the 115 public training pages by pixel-equivalent target, hold out every group exactly once with five shuffled GroupKFold splits (seed 83). A model sees only the fit pages of its fold. Refit from scratch using seeds 830–834 with the C82 update count, two CPU threads and fixed model code. Freeze each fold's predictions before computing its scores, reload in a second process. No C82 test inputs, weights, grades or answers in those processes. Aggregate squared error and counts across all folds before the square root. Require lower RMSE in each fold and a positive paired 95% lower bound across 36 templates (2,000 draws, seed 83). Report a paired comparison conditional on these folds. C82 used this training data for development, so this is a check of the split mechanism on reused data.

**C83 COMPLETED.** All five template-disjoint folds improved. With 115 held-out page predictions over 36 source groups and 22,670,280 pixels, global RMSE fell from 0.053658 to 0.026604. The paired reduction was 0.027054 [0.025350, 0.028694]. Five fits took 53.94 s. Reloading all five models in separate processes reproduced the forecasts exactly. This supports a transferable local correction within the dataset. The folds share training examples and draw from the same document collection. A fresh scanner or collection is still an external validation question. [Errors and aggregate](../benchmarks/campaign/reports/documents-oof-c83.json)

## C84 · 2026-12-13 · Notebook methods and reported effects

**PLANNED.** Use public Meta Kaggle v2428. Join the two CurrentRanking lists (Competitions and Scripts, places 1–250 inclusive) to public current versions via author ID. Sample at most 24 versions per author by votes then version ID, at most two per competition per author. Require a recorded competition source. Retain the complete selection and failure counts even if downloads stop. Inspect source statically. Count exact duplicates once and distinguish syntax observations, inferred dependencies, ranked team reports and matched results. Revisit the 2,478 first posts from the frozen C51 catalogue. Publish only public source pointers and derived evidence. A reported direction needs an explicit comparison and a checked source location. An absent direction means unknown.

## C85 · 2026-12-13 · Research, exploratory analysis and testable plans

**PLANNED.** Before any modelling, search task evidence with source exclusions, profile only the development inputs, check which columns and split units are safe and request a bounded shortlist of distinct matched experiments. A target copy, group overlap or reversed time boundary in fixtures must trigger a warning or block training. Check stability under replay and reordered rows where order has no meaning. Preserve the earlier skill and research snapshots for the matched comparison.

## C86 · 2026-12-13 · Same-budget planning on ten OpenML classification tasks

**PLANNED.** The [ten CC18 inputs](../benchmarks/system/planning-c86-data.json) were selected by public metadata before fitting. No new scores have been read. Selection is purposive and limited to tabular classification. Reserve one of five StratifiedGroupKFold panels with shuffle seeds 271 and 811. Keep equal feature vectors together, also hold out BookID on authorship and Abbrev on eucalyptus. Remove grouping columns from predictors. Take the first fold with all classes trainable in each of three inner folds. Drop missing labels. Only the trusted splitter can see outer labels before scoring. Planning uses seed 271 training summaries only for that seed and seed 811 training summaries only for that seed. No names, held labels, scores or cross-arm feedback in the choice prompts.

Compare plain Codex, the C83 brief and C85 investigation using the same two option orders, task description, common dimensions, response format and model. Choose two challengers to standardized logistic regression from regularization, polynomial interactions, radial kernel, nearest neighbours, extra trees and histogram boosting. Use the same three inner splits, highest pooled accuracy then stable name, and a single refit. Share identical fits by exact task, split and recipe. Each arm gets ten logical fits per order and seed. Report both orders, all losses and ties, accuracy and log loss, cache savings and a paired 95% resample interval over ten tasks. Promote only if mean accuracy gain has positive lower bound over both controls and neither order loses on average. These are planning comparisons. A separate one-variable audit compares standardized logistic regression, stronger regularization and an interaction expansion under the same split policy, independently of selection. Treat all held results as consumed after this analysis.

**C84 expansion registered.** The direct source host returned HTTP 429 at request 535. Stop that pass and retain its receipts. For breadth, process the separate [archived Kaggle collection](https://github.com/sajedjalil/Data-Science-Pipeline-Detector/tree/d45eb220eb6a28da69b4781fbc18945e2cb47e21/dataset) in full with the same two MiB limit. Match historical public handles only through unique archive metadata, record this weaker link separately and never attribute a final place to a notebook. Distinguish files, normalized programs, programs with detected calls and programs with traced dependencies. Resume direct coverage conservatively after cooldown with priority on authors missing a source.

**C86 COMPLETED.** Codex selected two additions per task, seed, prompt order and arm in 120 ballots. The pooled selectors delivered mean accuracy 0.828885 (plain), 0.828860 (C83) and 0.828660 (C85). The new evidence did not pass the promotion gate. Reusing the same training calls across benchmark arms saved 976 of 1,200 logical planning fits. The two fixed ablations required 53 additional fits. The logistic optimizer warned of nonconvergence in both theorem-proving panels. Retain the original results and verify the affected fits. Equal fit counts do not imply equal token or time costs.

## C87 · 2026-12-13 · Empirical shortlist under ten fits

**PLANNED.** The ten C86 tasks are now development. Test whether a small training race can discriminate where added prompt context rarely changed the winner. Use the same grouped splits, menu implementation and seeds as C86. Fit four alternatives (linear, RBF, extra trees, histogram boosting) on one fold, retain two by accuracy and stable key, finish both remaining folds for those two, refit both. Permit a 50/50 probability average only if pooled inner accuracy exceeds the stronger single by at least 0.001. Keep single-model accuracy as a separate comparator. Ten fits per task and seed, no outer scores for selection. Compare to C86 plain and C85 averaged over both menu orders. Report costs and failures. Recheck all panels against a separate replay before making a reuse claim. Require further independent tasks for a default change.

**C85 COMPLETED.** Research cards, document-level comparisons and development diagnostics now drive a bounded list of proposed tests. The browser-free HTML report contains distribution summaries and source links. In a smoke test with 500 development examples from OpenML 11, five tests each linked two code examples. The optional pilot exported 125 predictions in input order. Further tests cover target copies, reversible recoding, missing roles, time and group boundaries, source exclusions, repeated inputs, stable HTML and cache verification.

**C86 VERIFICATION.** All 76 refitted label vectors matched their archived digests and accuracy values. Both optimizer warnings came from the pair-product ablation on task 1475. Neither affected an agent-selected final prediction. Pair products improved mean accuracy in eight tasks and worsened two, while mean log loss increased by 0.305 across all ten. Check tail confidence separately.

**C87 COMPLETED.** Ten calls per panel across 20 panels, repeated from scratch. Every result, including probability digests, reproduced. The blend was selected on seven panels. Mean accuracy rose from 0.82331 for the single finalist to 0.82651 for the policy, below plain at 0.82888. Mean log loss fell from 0.53148 to 0.52922. All paired intervals against the single and plain comparison crossed zero. Keep the screen optional and retain the prior default.

**C84 COMPLETED · 2026-12-13.** The two lists have 478 unique authors. Of 397 with eligible versions, 383 have Python coverage by direct author ID. The final coverage pass returned 50 downloads and ten size exclusions. Of the 5,118 sampled versions, 704 have an attempt and 4,414 remain pending. A second build from the published ledger and cached sources reproduced all four files byte for byte. Across the direct sample and the separate archive there are 84,907 distinct static programs, 71,370 with method calls and 37,010 with traced relationships. Of 2,531 programs linked to ranked authors by ID or historical handle, 826 have a trace. These counts describe the source archive. In the separate ranked writeup review, 63 comparisons gave 91 panel outcomes, including 15 reported regressions and 13 reports of no gain. No method is promoted on frequency.

## C88 · 2026-12-13 · Execute the proposed tests

**PLANNED.** Link investigation output to matched local comparisons. Use the same first 500 rows of the OpenML 11 development preview, the five proposed tests in their original order, accuracy as primary, log loss as a diagnostic, three group-preserving folds and seeds 271 and 811. Hold equal inputs together. Share only identical baseline fits. Require positive pooled accuracy changes on both repeats to justify further testing. Report every method including failures. Do not select or score on the remaining 125 rows. Check a separate regression example for direction and group handling. These are integration checks on development data.

## C89 · 2026-12-13 · Check trace coverage before using example paths

**PLANNED.** The first C88 example search returned ten code records with no adjacent edge for the method. Across the archive, polynomial interactions, nearest neighbors and histogram boosting had 428, 1,964 and 148 programs respectively with calls and no cross-method paths. Extend the static tracer with explicit scikit-learn constructors. Require import resolution and an existing typed dependency rule. Retain the same normalized source inventory and test shadowing and disconnected sites. Recheck all endpoint indexes and exclusions. Method counts and path frequencies describe coverage only.

**C89 COMPLETED.** Reparsed the full source inventory. All 84,907 IDs and their order matched the original. The updated tracer finds 39,442 programs with a dependency, 32,670 with a connection between different methods, and 5,561 distinct typed paths of three sites. The improved coverage includes 208 programs connecting polynomial interactions, 607 connecting nearest neighbors and 32 connecting histogram boosting. All ten C88 example slots have a method-specific connection after ranking the shortlist by local connectivity. Earlier numbers above describe earlier snapshots. The [current ledger](../benchmarks/campaign/notebooks-c84.json) is authoritative.

**C88 COMPLETED.** The 500 examples in the preview are the development indices of C86 task 11, seed 271. These rows exclude the complementary 125 for this comparison. Against standardized logistic regression, products improved accuracy by 3.6 and 3.8 percentage points and reduced log loss. Neighbors tied once and gained 0.6 points once with worse log loss twice. Extra trees, histogram boosting and stronger L2 lost twice. Shared controls saved 24 fits of 60. The grouped regression test verified the sign of loss changes. Updating code references changed the plan hash. All 12 prediction digests and metrics remained identical. [Replay](../benchmarks/system/probe_c88.py) · [Results](../benchmarks/system/probe-c88-results.json)

## C90 · 2026-12-13 · Check relevance of the reading list

**PLANNED.** The Balance Scale report matched "paired" to image denoising, "balance" to a simulation and "predict" to unrelated forecasts. Require the task's input types and explicit capabilities. Separate proposals needing a specific EDA check. Check the original query, a blocked text capability, time-series retrieval, capitalization of exclusions, and all prior C86 input hashes. Retain the five C88 tests and compare every prediction digest after changing the reading list.

**C90 COMPLETED.** The relevant tabular checks now retrieve tree controls and conditional class likelihoods without the image, game or time-series matches. Text evidence follows the declared input capability. The original C86 prompt bundle reproduced byte for byte. Every C88 fold, metric and prediction digest matched after refreshing the reading list. The plan digest changed with its sources. Regression tests also reject a prior brief from another task.

## C91 · 2026-12-13 · Does an adversarial review help a blinded return forecast?

**PLANNED.** On 18 non-overlapping UTC dates (June 1, 2026 plus 10 days per step) compare a plain forecast with a thesis, counterexample and uncertainty review inside one call. Request gpt-6.3-astra via the installed ChatGPT CLI. Stop on model substitution or tools. Inputs are rounded price and volume summaries through that date, without names, dates, prices or outcomes. Keep dates in separate contexts. No fitting or prompt selection. Repeat the reviewed arm with reversed rows every third origin beginning at zero. Allow 42 completed calls plus at most six transport retries. Use Binance spot BTC, ETH, BNB, XRP, LTC and SOL against USDT, a retrospective survivor panel. Check every monthly file against the publisher's SHA256, May through November.

Primary difference is reviewed minus plain Brier over **all** six names and all origins for positive close-to-close return from day +1 through +8. Negative favors review. Compare with 0.5 and a fixed 21-day momentum rule (0.55 up, 0.45 otherwise). Also report the paired circular block interval, length three dates, 4,000 draws, seed 91. For secondary diagnostics enter a long slot at p ≥ 0.55, leave the rest in cash, equal initial slots, no borrowing or reinvestment within a round. Report coverage, compounded return, exposure-matched uniform allocation, equal participation and round-end drawdown. Assume 10 or 25 bp per side and test delaying **both** fills one extra day. Compare reversed decisions by identity. No finding qualifies for deployment. Historical model knowledge, aliasing, prompt sensitivity and market dependence limit inference. Keep every failure and avoid optimizing on this panel.

**C91 COMPLETED.** All 42 ballots completed without a local fallback, observed tool use or transport retries. The receipt attests the CLI request, not the serving weights. Reviewed Brier was 0.248211 versus 0.251397 direct and 0.240463 momentum. The paired change was −0.003186 with a descriptive 95% interval [−0.011807, +0.004079]. Review won 9 dates and lost 9. Two of 36 repeated decisions changed sides of the action threshold with row reversal and a fresh generation. Review entered four of 108 slots versus 17 direct. At 10 bp per side returns were +1.20% and +2.80%, respectively. Keep the cheap comparison. No promotion. [Receipt](../benchmarks/system/trading-c91.json) · [Results](../benchmarks/system/trading-c91-results.json)

## C92 · 2026-12-13 · Does a target imply an entry?

**PLANNED.** Audit a scoring convention on the same 108 development cases after C91. Use hypothetical long limits 2% below the signal close, stop 4% below entry and target 4% above it, valid for seven complete UTC days +2 through +8 after the decision. Compare a stop-first barrier check ignoring entry against an entry-aware OHLC envelope. Count apparent wins without entry, unfilled, ambiguous, expired and resolved calls. Use p = 0.5 for the unconditional target event, 10 bp per side, no tuning. Validate both directions, gap stops, high before entry, double touches, missing days and right censoring. An accounting test only.

**C92 COMPLETED.** Ignoring entry produced 76 apparent targets. In 34 of them the limit never filled. Of 108 calls, 74 filled, 13 had multiple paths, eight had multiple outcomes and five differed in exit timing only. There were 23–31 target events. The mean per call after modeled costs spans −0.172% to +0.311%. Never interpret this mean as a portfolio return. This counterexample uses our fixed calls, not the upstream author's trades. [Transitions](../benchmarks/system/trading-c92-results.json)

## C93 · 2026-12-13 · Does a transferred rule pick better assets or just hold more cash?

**PLANNED.** On the same six survivors use daily closes from October 2021 through December 2025. Evaluate returns ending January 1, 2022 through December 31, 2025. No C91 outcomes overlap. Transfer six fixed long-only rules from the reading list. Compare 50-close trend, per-name volatility cap (40% annualized divided by trailing 30-return sample volatility, clipped at one), their product, two best trailing 21-day returns, two worst seven-day returns and normalized inverse 30-day volatility. Equal slots before filters. Use daily rebalancing at close one or two days after the signal, explicit drift, 10 and 25 bp per traded notional, initial entry and final liquidation. Cash and equal weight are common controls. Match each day’s *target* exposure by distributing it uniformly as an additional control.

Primary screen is the paired average daily net difference against the matched target control at 10 bp and one day. Require a positive simultaneous lower bound across the six arms (centered max of means, 2,000 shared circular 30-day block samples, seed 93), positive difference in at least three calendar years and positive stressed difference at 25 bp and two days. Report gross and net, turnover, drawdown and calendar slices. No winner selection on cumulative returns. This checks a retrospective rule family on a small convenience universe. It cannot certify alpha. No fitting, adaptive search or brokerage connection.

**C93 COMPLETED.** Checked 306 monthly inputs and replayed all 1,461 dates. None passed. Momentum added 2.292 bp per day relative to matched allocation but only in two years and lost 2.098 bp/day in the delayed higher-cost case. Volatility capping returned 108.11% compounded with 44.24% drawdown on this survivor basket. Reallocating its target exposure uniformly did better at 118.83%. This suggests a separate test of *when* to reduce exposure, not a claim that asset-specific sizing adds value. [Full diagnostics](../benchmarks/system/trading-c93-results.json)

## C94 · 2026-12-13 · Check the timing hypothesis on other names

**PLANNED.** The C93 matched control is now a new hypothesis. Lock its exact formula (mean of six capped 40% / trailing 30-day annualized sample volatility factors, distributed equally). Compare with a constant two-thirds equally distributed, chosen near C93’s 65.68% average, and show full investment and per-asset cap as descriptive controls. Use ADA, DOGE, LINK, DOT, BCH and TRX against USDT on Binance, a second retrospective panel. No data-based replacement of assets. October–December 2021 supplies warm-up. Evaluate January 2022–December 2025 separately from January–November 2026. These are new names on correlated dates, not independent future data.

Restart from cash for each window and liquidate. Use C93 execution. Measure paired mean daily log growth minus static with a single lower bound via the C93 block procedure. Report drawdown and full paths under the registered costs and lags. Require positive lower bound, no worse drawdown and positive lag-two 25 bp difference in both periods. Also report the mean target exposure and the return of a retrospective constant with exactly that mean as a descriptive confound check only. No further tuning on either basket.

**C94 COMPLETED.** Checked 372 further monthly archives. On the second basket the timing rule gained 2.166 bp/day in mean log growth over two-thirds allocation during 2022–25. The one-sided lower bound was −0.264 bp/day. January–November 2026 reversed the sign (−1.440 bp/day) and worsened maximum drawdown to 41.92% versus 38.39%. Neither window passed. Retain the timing control for diagnosis and decline promotion. [Window and stress results](../benchmarks/system/trading-c94-results.json)

## C95 · 2026-12-13 · Does selection transfer across folds?

**PLANNED.** The C86 prompt changes lost or tied. Test a different intervention on 16 UCI tasks. Train three registered recipes once per split, three folds and three refits (12 attempts). Reuse every forecast across RigorML, the existing single/equal rule, the unguarded pooled maximum and plain Codex. Seeds 271 and 811, only 271 for chronological tasks. Split exact duplicates together for grouped tasks. Use distinct recipes for text. Hold the last quarter of time units out of chronological development. These are retrospective public datasets and some have been used in prior investigations.

Freeze all choices before any test grading. Offer singles, equal thirds and pair weights 1/4, 1/2 or 3/4. Additionally offer log-domain blends on log errors, temperatures 0.7 and 1.4 on log loss, positive thresholds 0.20, 0.35 and 0.65 alongside 0.50 on F1. Break pooled ties in favor of the incumbent, then simpler rules. To switch, require greater than 0.001 full development gain and positive pooled gain on meta-validation, with strictly positive gain in a majority of meta-folds. Re-select BOTH rules on the other folds for each evaluation, only on earlier folds for chronological tasks. This is a stability diagnostic. Base training sets overlap.

Plain Codex (gpt-6.3-astra, low effort) picks once from the same complete menu per presentation, two shuffled presentations per split with anonymous numeric development tables, no tools or held scores. Compare mean held metric by task across presentations and seeds. Primary endpoint is wins minus losses over Codex divided by tasks, oriented by metric, ties at 1e-10. Report a paired 95% percentile interval with 10,000 resampled UCI sources, seed 95, grouping three review domains together. Also report incumbent and pooled contrasts, per-task scores, coverage, training and inference costs. Require positive lower bounds against both Codex and incumbent and no family with more losses than wins before considering any default change. This tests selection given fixed trained models, not independent end-to-end agent ability. No tuning on this panel.

**C95 COMPLETED.** On 29 panels (348 attempts, 58 Codex answers), the transfer check beat the existing control 9/6/1 by task (wins/ties/losses). The net win rate interval was [0.143, 0.786]. Against Codex it went 3/9/4, interval [−0.357, 0.286]. Against always using the best pooled option it went 1/11/4. The overall gate failed. Keep the new path opt-in. The largest descriptive gains over the incumbent came on F1 tasks. The winning choices also changed composition, so these observations cannot isolate a threshold effect. The time series check protected MPG but missed smaller gains on estate and appliances. [Tables and scope](../benchmarks/system/DECISION.md)

## C96 · 2026-12-13 · Average the decision under uncertainty

**PLANNED.** The C95 veto often lost small gains. Test an alternative to picking a single rule. Use 16 other UCI datasets, one split each (seed 367), two Codex presentations of the C95 menu and the same three-by-three base design with 12 fits. No C95 observations enter any C96 fit or evaluation. Some sources have appeared in earlier, unrelated RigorML tests. All metrics and outcome definitions are fixed before training.

Adapt [agnostic Bayesian ensembles](https://proceedings.mlr.press/v32/lacoste14.html) to the C95 grid. On each of 128 draws assign one independent Exp(1) weight per out-of-fold row, group or block of seven consecutive observed dates. Preserve the underlying chronological folds. Recompute the task metric with those weights. Split one vote evenly among numerical ties within 1e-12 of the optimum. Average the resulting probabilities or regression predictions using vote shares, in metric space for log errors. Average F1 cutoffs by the same shares. All scores and transforms are local. Only the same anonymous, unweighted grid goes to Codex. Both sides share the learners. RigorML uses an additional calculation on development rows unavailable in the prompt. This compares a numerical procedure to menu selection.

Primary tests against Codex and pooled grid selection. Also report C95 transfer and incumbent. Use C95 net wins, source bootstrap and family veto for the two primary contrasts, one source per task. No default changes on failure. Freeze all proposals and predictions across all 16 before grading. Report data access, prediction reproducibility, overhead, positive and negative outcomes. No adaptive changes to the protocol on this panel.

**C96 COMPLETED.** Resampling beat the existing control 11/2/3 and the transfer veto 9/3/4. Against plain Codex the record was 7/3/6 and against the pooled grid 8/3/5. The primary net win intervals included zero (respectively [−0.375, 0.500] and [−0.250, 0.625]). The largest gain over Codex occurred on glass. Small changes such as grid AUC deserve scrutiny. No promotion. [Evidence](../benchmarks/system/decision-c96-summary.json)

## C97 · 2026-12-13 · Which observed differences survive paired resampling?

**PLANNED, post hoc.** Scores are open. Make the uncertainty and the F1 decision threshold explicit on all 45 C95–96 panels. Preserve all original choices and data. For each panel resample registered held units with replacement, 2,000 draws, seed 97. Use the same sample across predictors, averaging the two Codex metrics on each draw. Exclude draws with an undefined binary ranking or F1 comparison. Compare the selected scores to the incumbent and to Codex. For F1 also compare the selected decision against its own probabilities at a fixed 0.50 cut. Report pointwise paired 95% intervals and valid draw counts. No aggregation of unlike metrics, no multiple-testing claims, no reselection and no further model calls. This can localize a change and diagnose uncertainty conditional on fitted models. It cannot certify out-of-domain gains.

**C97 COMPLETED.** [All 45 paired checks](../benchmarks/system/decision-c97.json) were replayed. Three intervals against Codex were strictly positive, one was negative, 38 contained zero and three were unavailable with only one held unit. With predictions fixed the F1 threshold gave positive lower bounds on both Bank and both SMS panels and on Shop. Pulsar's interval included zero. Shop gained 0.2298 F1 versus its own 0.50 decision, while Codex's different proposal still scored 0.0062 higher. These are exploratory checks of already observed test sets. The threshold must be learned on development data and travel with the model.

## C98 · 2026-12-13 · Does changing the inputs help more than changing the decision?

**PLANNED.** On the 24 earlier C95 and C96 tasks with a single target and two or more numeric inputs, reuse the first registered split per task. The held outcomes for the original systems are known. This panel is exploratory. Rerun the three raw candidates, then isolate three additions. Compare (1) clipped linear ramps between consecutive empirical quantiles and (2) products of standardized features against the unchanged linear model. Compare (3) standardized sums and differences against unchanged histogram boosting. Use at most 32 varying inputs for ramps and 32 numeric pairs, selected without labels by a deterministic blend of correlation and pair coverage. Keep the original features. Learn transformations inside each fit. Confirm export parity and row identities before grading.

The feature policy replaces a slot only with a matched improvement beyond 0.001 pooled OOF units and a strict majority of folds. Require improvement on the last window as well for time tasks. Break ties in registration order. Recompute the same 128-draw C96 decision on the three selected members. Compare with resampling the original three, using the same splits, seed and decision grid. The feature policy costs 24 pipeline fits versus 12 for the control. Report single-model contrasts, exact changes, failures and costs separately. No repeat tuning on this panel. Use a paired source bootstrap of wins minus losses divided by tasks (10,000 draws, seed 98, 1e-10 tie tolerance). Seek independent confirmation before considering a default change.

**Pre-grade correction.** The first C98 freeze stopped on two short series. Seven consecutive distinct OOF time points per block gave only one unit. No held outcomes were opened. For these short series only, resample entire existing OOF validation windows under both policies. Leave held uncertainty unchanged. Keep the failed preflight separate and restart the panel from scratch.

**COMPLETED.** All 24 panels froze before grading. Archived C95 transfer or C96 resampled scores, incumbents and pooled references match within 1e-10. The abandoned initial pass cost 262 successful fits and produced zero grades. The complete restart cost 576 fits (63.60 summed fit seconds). Ramps against the original linear learner won/tied/lost 18/0/6, products 14/0/10, projections against the histogram learner 9/2/13. The full policy against C96 was 8/4/12. Its net win fraction interval spans zero, with adverse conditional intervals on Seoul and garment. A useful single-model change does not guarantee a better ensemble. Keep the strategy experimental.

## C99 · 2026-12-13 · Does the C98 signal transfer at equal fit counts?

**PLANNED.** Use the 16 separate datasets and metrics pinned in `benchmarks/system/feature-c99.json` with no task in C95/C96. Take at most 2,500 rows without replacement using seed 99, drop the phone identifier, keep identical input vectors together, and use one untouched outer split per table (seed 431). Use distributed numeric codes except for the declared nominal fields. This is a new archive panel for this experiment, with public sources and possible earlier exposure. Freeze every arm on every task before opening any grade.

Primary contrasts are ramps vs raw linear (4 fits each), and full C98 selection vs averaging two seeds of each raw candidate before C96 selection (24 fits each). Secondary contrasts include substituting ramps directly for the linear slot while preserving both raw tree slots, vs using all raw models (12 fits each). No OOF veto or retraining for that fixed substitution. Reuse 12 common raw fits and 12 variant fits, add 12 second-seed fits (seed offset 1,000, identical rows, arithmetic prediction means), 36 physical fits per task. Use 128 decision draws with the original seed, the same folds and rule menu. Reuse C98 task statistics with seed 99, also record paired held uncertainty. Fit counts match within the primary contrasts. Time and latency may differ. No selection by outer grades. A loss or an inconclusive result will be reported.

**COMPLETED.** Eight PMLB tables used grouped splits and eight used IID splits. Across 5,182 held rows, ramps vs raw linear went 12/0/4 with a net win fraction interval [0, 0.875]. The full policy against two seeds went 8/0/8 [−0.5, 0.5]. Against raw resampling it went 7/2/7. Direct replacement went 5/1/10. The full policy beat two seeds on Monk2 and lost on Churn and Waveform with conditional intervals excluding zero. All 576 physical fits completed in 83.86 summed fit seconds. Preserve the controls and test contributions to the mixture before dropping a learner. [Records and context](../benchmarks/system/FEATURES.md)

## C100 and C101 · 2026-12-13 · Does adding a vote improve the mixture?

**PLANNED.** Before running either panel fix greedy selection with replacement for 32 additions. Evaluate the original three learners (12 fits) and a library that retains them alongside ramps, products and projections (24 fits). Select by pooled OOF log loss for classification and by the declared mean target error for regression, mixing in log space for log metrics. Resolve exact ties by library order. For F1 choose among the four existing thresholds on the finished OOF mixture. No temperature search. Keep all raw terms available even when a variant wins on its own. A better learner that duplicates the other predictions may deserve zero weight.

**C100** is retrospective. Refit the 45 panels from C95 and C96, including text, multi-output and chronological tasks. Freeze and verify every panel and replay the two original Codex votes before comparing. Compare the three-model greedy rule with C96 resampling and the mean of the two historical plain Codex scores per split. Average splits within each of the 32 tasks. Use a paired source bootstrap (keep the three sentiment domains together). The model calls saw only summaries of the original grid. Numerical strategies use row-level OOF forecasts. Report the two prior studies separately too. This compares selection given fixed predictors and known historical tasks.

**C101** uses 16 separate PMLB tables from `benchmarks/system/stack-c101.json`. Use C99 preprocessing and duplicate checks, seed 101 for sampling up to 2,500 rows, seed 577 for splits. The main contrast at the same 24 fits is retaining all six learners for greedy stacking versus replacing slots by individual improvements as in C98. Also compare the raw three-learner stack against raw resampling (12 fits each) and measure the incremental impact of the extra library on stacking (24 vs 12 fits). No ballots on this panel. Freeze predictions for all tasks before scoring. Report wins, ties and losses (tolerance 1e-10), 95% source intervals with 10,000 draws and seeds 100/101, and conditional paired intervals. One split per new task. Keep the existing defaults unless the results warrant further independent confirmation.

**COMPLETED.** The 61 frozen runs used 924 pipeline fits. Both original Codex forecast hashes matched on every historical split. On 32 tasks the greedy rule went 7/6/19 against the mean Codex score and 9/3/20 against resampling. All five text tasks lost against Codex. All nine text splits assigned every vote to the joint word and character pipeline. The comparison also changes calibration and mixture weights. It cannot attribute the loss to a single cause.

On the 16 separate C101 tasks, retaining six learners went 6/2/8 against replacing individual slots and 9/4/3 against a three-learner stack at half the training budget. The latter gains include four positive conditional intervals. There is no general advantage at matched cost. Keep both modes experimental, with a calibration control as the next targeted test. [Records](../benchmarks/system/STACKING.md)

## C102 and C103 · 2026-12-13 · Does confidence explain the text regressions?

**PLANNED.** On log-loss tasks only, keep the exact votes from C100. Fit one positive inverse temperature bounded to [0.25, 4] on the pooled OOF probabilities after combining. Accept it only if development cross-entropy improves by more than 1e-12. Neither the membership nor the class ordering may change. The same OOF labels select weights and temperature, so use held rows to assess the whole pipeline. Three folds, three predictors, 12 base fits plus this scalar search. Compare both the same unscaled stack and C96 resampling. Track accuracy and paired held uncertainty as well as mean log loss. No follow-up tuning.

C102 revisits every historical C100 log-loss task and checks the original stack forecasts and 2 Codex ballots per split. These are exploratory known outcomes. C103 uses new public text tasks and official test files. Take up to 3,000 training rows per task with seed 103 before the standard grouped outer reserve and three-fold pipeline. Never open the internal reserve for C103. Use TweetEval emotion, hate, irony, offensive and sentiment, AG News title plus body, and the first 12 Banking77 categories alphabetically from training to bound memory. Remove train/test text overlaps from training by whitespace-normalized casefolded text. Group duplicate texts in all splits and for uncertainty. Use every eligible official test example, with the Banking label subset defined from training. No validation files, no leaderboard metric claim. Lock every forecast before scoring. Report wins, ties and losses (1e-10), individual 95% paired intervals (1,000 draws), costs and regressions. Five tasks share the TweetEval collection. Do not treat them as five independent archives.

**COMPLETED.** C102 reproduced all 10 prior unscaled panels and their 20 Codex forecast hashes. On the seven old log-loss tasks, calibrating after stacking improved six against unscaled stacking and six against the mean Codex menu score. The latter includes a win on Glass despite calibration worsening the unscaled stack there. YouTube has one held video and no paired interval. These are exploratory results after studying C100.

C103 used 84 fits, 26,399 official test rows, and discarded 254 matching text rows from training before sampling. The temperature change preserved all 26,399 class decisions. Log loss fell on five tasks, with four positive paired intervals and two negative intervals. Against C96 the record was also 5/0/2 with three positive intervals and one negative interval. Results depend on the control. [Protocol and cases](../benchmarks/system/CALIBRATION.md)

## C104 · 2026-12-13 · Where did the probability loss come from?

**POST-GRADE DIAGNOSTIC.** Decompose the fixed C102 and C103 log-loss changes into contributions on rows originally right and originally wrong. Check that they sum to the measured gain. Also report confidence, accuracy, ten-bin reliability, high-confidence errors and probability loss. Keep held rows, weights, temperature and policies fixed. This is a retrospective audit with no new fits or tuning.

**COMPLETED.** All 17 decompositions sum to the original held gains. On AG News, +0.15866 on correct predictions outweighed −0.09887 on errors, while the error rate above the confidence floor increased. On TweetEval hate, +0.01791 was smaller than the adverse contribution of −0.09154. Top classes did not change. The new diagnostic checks the two strata and high-confidence coverage. [Inspection records](../benchmarks/system/confidence-c104.json)

## C105 · 2026-12-13 · Fold agreement for probability forecasts

**REGISTERED BEFORE MODEL FITTING.** The text transfers in C103 suggest a few confidently wrong forecasts can erase an otherwise useful change. Following [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html), keep all 32 ensemble votes fixed. Fit one temperature per development fold. Use the closest optimum to 1 only when all folds want the same direction and none loses log loss under that change. Otherwise keep 1. This agreement check is a new hypothesis. All folds participated in voting, so these internal checks cannot estimate test performance.

Freeze [twelve PMLB tasks](../benchmarks/system/consensus-c105.json) outside C99 and C101, at most 2,500 rows each. Group duplicate feature rows, use three development folds and repeat at seeds 1051 and 1052. Lock **all** predictions before any grading, 12 pipeline fits per split. Primary contrast is held log loss against pooled temperature, averaged within task across seeds. Report paired task bootstrap, raw stack, transfer, resampling, largest losses, and argmax changes. Keep opt-in unless the gain has a positive 95% lower bound with no changed decisions. Stop at 288 fits or 45 minutes. Any missing split makes promotion inconclusive. No language model is being run as a competitor in this experiment.

**COMPLETED.** [24 locked splits](../benchmarks/system/consensus-results.json), 288 fits and 8,777 held predictions including repeats. Consensus changed temperature on 15 splits and retained 1 on nine. No class changed. Consensus beat pooled temperature on four of twelve tasks, losing eight. Mean log-loss gain was −0.000411 [−0.001030, +0.000241]. Dermatology lost 0.002478. Against unscaled voting the record was 8/4/0. Keep the veto experimental. Pooled temperature beat transfer on 11 tasks and lost one. This secondary contrast motivates a routing test.

## C106 · 2026-12-13 · Pick a rule by metric before reading the score table

**RETROSPECTIVE DESIGN.** Use pooled calibrated votes for log loss, Bayesian resampling for the other supported metrics. No data-dependent exceptions. Reuse C95/C96 forecasts with the C100 and C102 replays. Check both Codex choices against their original output hashes. Average their scores within split, then splits within task. Resample whole sources for the net win fraction. Report all 32 tasks and every metric, with no new fits or agent calls. These cases influenced the design. This comparison can locate weaknesses but cannot qualify a default or claim agent superiority.

**COMPLETED.** [Replay](../benchmarks/system/metric-c106.json) over 45 splits, 32 tasks and 30 sources. Against the 90 archived Codex ballot scores this yields 16 wins, four ties and 12 losses. The source bootstrap for net wins per task spans −0.1875 to +0.4375. The same rule scores 19/4/9 against transfer. Log loss was promising at 6/0/1, F1 was weak at 1/0/3 and RMSE split 4/0/4. Surface the rule as a challenger with a matched control. Do not select by looking at the held table.

## C107 · 2026-12-13 · Can a task retrieve an actionable comparison?

**REGISTERED BEFORE RETRIEVAL.** Check twelve user-style briefs against the intended organizer records in the new paths collection. Include sparse budget text, clinical entity linking, long documents, cloud masks, kelp masks, image copy retrieval, electricity lags, cold starts, storm videos, airport delays, incomplete industrial sensors and spectra. Require a top-three hit per brief. Check exclusion with both canonical and Kaggle URL forms. Reject unknown topics. Additionally compare searchable method coverage with the older primary-writeup drafts at the same topic IDs. A hit is an engineering check on known paths. It cannot establish blind retrieval quality or prediction gain. Limit to local source processing with no training.

**COMPLETED.** All twelve known organizer examples appeared first on the registered prompts. The unrelated query abstained, source exclusions operated before export, and the twelve previous-only hits remain in the original index. Of 2,478 ranked Kaggle writeups, 1,927 matched at least one new pattern and 1,228 matched the older draft rules. The two sets differ by 711 new and 12 previous-only hits. A match can concern an unsuccessful attempt. [Scope and retrieval checks](../benchmarks/campaign/SOLUTIONS.md).

## C108 · 2026-12-13 · Does a finer operating point recover F1?

**RETROSPECTIVE DESIGN.** C106 lost three of four F1 tasks against mean Codex menu scores. The decision grid used four cutoffs, then averaged choices. Reuse its original resampled probabilities on all six historical splits, holding every learner and ensemble weight fixed. On each development fold enumerate decision boundaries in descending probability order. Keep tied scores together. Take the strictest optimum, then use the median fold cutoff for deployment. Test one rule, with no tuning by task. Freeze all six cutoffs before reading held labels. Compare F1, precision and recall at the new and original cutoffs, then F1 against the mean of both frozen Codex scores. Average within task. No new fits. This is a diagnostic on known tasks with shared ensemble selection, so leave the rule opt-in regardless of the result. [F1 threshold research](https://arxiv.org/abs/1402.1892) and [validation guidance](https://scikit-learn.org/stable/modules/classification_threshold.html) motivate separate cutoff fitting. The median rule is our hypothesis.

**COMPLETED.** [Six splits](../benchmarks/system/threshold-c108.json) with unchanged forecast hashes. Median cutoffs won on pulsar and shop but lost on bank and SMS. They beat the average historical Codex option score only on shop. In SMS-811 recall fell from 0.9369 to 0.9078 without a precision gain. Preserve the existing selection rule. Expose the threshold experiment separately for any model with binary OOF probabilities.

## C109 · 2026-12-13 · Protect the host agent's first solution

**REGISTERED BEFORE TRAINING.** Freeze a standalone control written by the current Codex session before requesting the new runner's research or inspecting any new scores. Use word TF-IDF with balanced logistic regression for text, extra trees on tabular data and log-transformed targets for RMSLE. Preserve source, fitted model and predictions. Existing UCI data and earlier results are known to the author. This study measures whether research can improve a fixed solution. It has no fresh, isolated plain-Codex session.

Use the archived CSV contracts for ionosphere, wine, concrete, Amazon Cells, SMS, airfoil, YouTube, Seoul and bikes. Use seeds 1091 and 1092 for independent and grouped tasks and only 1091 for each fixed chronological split. Within each panel reserve the outer quarter for a read-only audit, then reserve a quarter of the remainder for confirmation. Use three development folds. All arms get the same splits and seed schedule. Keep the existing chronological gaps. Resample whole entities or seven successive time points for time tasks.

Allow the control plus at most two challengers, at most 12 pipeline fits per panel and 192 across 16 panels. Register challengers after the control locks and before fitting them. Compare one development winner with the control, requiring a majority of improved folds, the latest fold on time splits, positive pooled gain and a positive lower bound of a paired 95% confirmation interval with at least eight independent units. Unresolved results retain the control. Freeze all decisions before opening any audit targets. Record failures, changed decisions, signed audit gains and losses, and compute. No adjustment of this protocol after seeing the results.

**C109 challengers registered after 16 control locks, before additional fits.** Original SHA256 `b25e5f2bd8106bfc2d1f4236ec63ed4acce6990b2c7eba76d08f368e3a8c86b9`. Research used development rows. The two demand briefs incorrectly mentioned weather. The tables expose calendar variables only. Corrected both queries before selection, keeping the initial plans. Test the same pair on every seed of a task.

| Domain | Standalone proposal | Second proposal |
| --- | --- | --- |
| Small numeric measurements | Standardized Nyström RBF basis with ridge or logistic regression, testing smooth local effects | Histogram boosting for thresholds |
| Short text | Binary word and bigram [log-count ratios](https://aclanthology.org/P12-2018/) with a logistic head | Joint character and word TF-IDF for spelling variants |
| Hourly counts | Pooled ridge with hour, working day, weekday and season interactions, inspired by [calendar conditioning](https://github.com/drivendataorg/power-laws-cold-start/blob/a22192b86b31c9f9f9f55cf108f1c3aa9c9ce9b1/README.md#L28) | Histogram boosting |

These are comparisons of whole pipelines. They cannot isolate the contribution of any one component. No new parameter trials. [Tree benchmark](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html) motivates the boosted comparator. A source's performance does not transfer by assumption.

**C109 graded.** Sixteen decisions were frozen together. 192 pipeline fits, zero failures, eight finalists, two replacements. Ionosphere 1091 gained 0.017275 log loss. Seoul lost 0.141262 RMSLE. Fourteen retained controls are exact ties. An exploratory inspection after grading found no closure hours on Seoul confirmation and 247 on audit. Audit RMSLE during service alone was 0.73908 vs 0.85656 for the replacement. Treat this as a signal to measure regime support prospectively. Retain the recorded loss and the original selection procedure.

## C110 · 2026-12-13 · Research under explicit evidence constraints

**Before collection.** Sample up to 500 pending public notebook versions from the two C84 top-250 author lists. Prioritize financial and temporal contests, then coverage of other competitions. Stop on rate limits. Analyze syntax and explicit data dependencies without running third-party code. Deduplicate against the full C84 archive and report author ranks separately from contest results. Mine the existing archive for matched paths and missing links. Audit task routing on distinct domains, check source exclusions, stale inputs, shifts and artificial signals. No performance inference from author ranks, social reports or path counts. Freeze every new model decision before any new held assessment.

**C110 collection.** 500 versions, 443 downloads, 310 new normalized programs, 116 duplicates, nine other languages, eight without parsed Python, 54 size skips and three connection failures. The new cohort spans 231 competitions. The direct-source rescan includes 910 distinct programs, 4,939 adjacent receiver chains and 510 distinct chain signatures. A negative period, centered window or backfill is a review site. Its use to construct a target may be valid.

## C111 · 2026-12-13 · Short-horizon book diagnostics

**Before downloading quotes.** Use all five level-one [LOBSTER public samples](https://php.lobsterdata.com/info/DataSamples.php) for 2012-06-21. No tuning. Freeze a common five-second decision grid, 100 ms simulated entry delay, one-second holding period, maximum quote age two seconds, one displayed unit per side, zero explicit fees as an optimistic diagnostic. Predict the sign of the move with displayed queue imbalance, one second of past order flow and a one-grid lag of queue imbalance as a timing control. Allow neutral forecasts. Compare signed midpoint movement and a hypothetical crossing on both sides on identical valid opportunities. Keep invalid rows in coverage counts. Recheck at 500 ms without selecting a delay by performance. Split by symbol. Evaluate only aggregate results, no real orders, no profit or cross-day inference. Reject the transfer claim if quoted spreads erase the apparent gain. This is a retrospective diagnostic on one known sample day.

**C111 graded.** 1,041,889 updates. At 100 ms entry delay 14,341 opportunities had the required history and 12,876 had usable entry and exit snapshots. Queue imbalance gained 0.06590 basis points on the signed midpoint and lost 3.50883 basis points crossing both sides. The flow measure gave +0.04388 and −2.95414. All ten symbol and delay cells were negative after crossing for both signals. Missing opportunities remain unknown. No passive strategy was evaluated.

## C112 · 2026-12-13 · Broaden the author sample

**Before the second collection.** Keep all 500 C110 receipts, including skipped versions. Take the next disjoint 500 pending versions in the same fixed queue to broaden the contest mix beyond the initial temporal emphasis. Keep the two MiB limit, source rate control, static-only analysis, duplicate accounting and full exclusion of matched copies. Preserve the C84 snapshot and publish a single combined supplement. Evaluate per-contest comparison coverage on all eligible primary writeups, with one contrast per contest and no causal inference.

**C112 stopped at the service limit.** The next 161 requests returned 127 sources, 28 size skips, five connection failures and one HTTP 429. No further requests after the rate limit. Of 1,000 prespecified versions, 339 remain pending. The pooled supplement adds 388 distinct programs across 309 contests. [Static coverage](../benchmarks/campaign/STUDY.md) now includes 85,295 programs, 39,614 graphs and 343,205 dependency edges. Among 538 contests with top-ten posts, 416 had distinct ranks and 334 yielded a contrast after removing ambiguous and uninformative pairs.

**Implementation checks.** Tested route selection on 18 curated briefs plus four non-market controls. A stock-return prompt initially fell through to generic tables. Corrected the route and retested. Those examples are development checks. Synthetic controls exercised novel states, role columns, asynchronous release and label cutoffs, a fake action dependence, a redundant predictor and a fill-only refusal. The guard was introduced after C109. No new estimate of its performance or agent superiority is claimed.
