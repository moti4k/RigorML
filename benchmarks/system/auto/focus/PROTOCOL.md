# Does training the stacker on difficult rows travel?

Transfer one component of the [tenth-place S6E11 account](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/763673), normalized lines 3–21 in [Meta Kaggle 2431](https://www.kaggle.com/datasets/kaggle/meta-kaggle/versions/2431). The source also excluded contest-specific regions and used a much larger prediction bank. Omit those rules. No test-set labels, rankings or predictions are available to selection. Fix before fitting.

Use four public binary classification tasks from [OpenML-CC18](https://docs.openml.org/benchmark/) with UCI attribution, outside the earlier reader study. Selection required accessible archives, available official split files, distinct domains and a verifiable license. This is a convenience sample. Results describe the supplied splits. In particular a random split cannot certify a forecast on future days. Use all ten published test folds in repeat zero. Infer the rare class on each fit only. Remove Study and Run for climate simulations and timestamp, cylinder_number and job_number for printing. Retain all other inputs. Encode categories and fit preprocessing inside each inner training set.

Generate three-way stratified OOF predictions from scaled logistic regression, a random forest, extra trees and histogram boosting. Use fixed seeds 421 and 947. Midpoint empirical ranks under the outer training OOF distribution, clipped to [0.5/n, 1−0.5/n] before log odds, also transform outer test scores. Refit each base estimator on outer train. No label-selected zero-risk zones. Compute the mean logit rank per row.

* Control. Fit a logistic stack with C=0.005 on all OOF rows.
* Candidate. Use only rows above the 60th percentile of the mean logit rank. Evaluate every outer test row.
* Size control. Take the same number of randomly chosen rows without replacement.
* Stateless reference. Use the mean logit rank directly.
* If only one class is retained or a selection is empty, fall back to the full stack and record the failure. No retuning.

Report mean within-fold ROC AUC, averaged over folds then seeds for each dataset, alongside average precision, positive retention and log loss. Track CPU and wall time, fit counts, failures and prediction hashes. The unit of generalization is a dataset. Seeds and folds are repeated checks. Require positive AUC deltas over both fitted controls in both seeds on at least three tasks and no dataset-average loss of more than 0.002 AUC against full fit before testing a larger replication. No automatic promotion. Record calibration harm even if ranking improves. Limit this proof to 30 active CPU minutes, one thread at a time, no new paid calls.
