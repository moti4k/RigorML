# Does learning a direction from errors add anything?

Use all 16 previously explored [PMLB tasks](../pmlb.json), existing ID exclusions and duplicate-grouped splits. This is development. Seeds 551, 552 and 553. Keep the existing fit, check and audit boundaries. No selection using audit labels. Each trial sees the same fit rows. Run on a single CPU and log time. Count a failed fit explicitly, never drop the task.

Use RMSE for regressions and multiclass log loss otherwise. Compare three policies on identical predictions.

1. Choose the lowest check loss among linear, Extra Trees, radial basis expansion and coordinate squares.
2. Also allow matched squared projections onto PCA directions or random axes.
3. Also allow directions learned from the fit linear model's centered residual, with either unit gain or bounded influence. For each of up to four directions per independent response column, test a squared signal. Also try pooling the conventional winner and a residual model equally. All choices use check scores only. Resolve ties toward the earlier policy.

Primary measure is 100 × (1 − third loss / second loss) on audit, averaged first over seeds then tasks. Report signed wins, losses, ties, extreme regressions, paired task resampling and every seed. Require a positive lower 95% bound and no task worse by more than five percent to consider a fresh replication. No default change on these data. Compare the individual candidate to linear even if the expanded policy keeps the prior winner.

The question comes from [Li's principal Hessian directions](https://escholarship.org/content/qt38m3m5pq/qt38m3m5pq.pdf). The estimator here uses regularized whitening and discriminative models. The identity based on Gaussian predictors does not justify a causal or curvature interpretation on arbitrary data.
