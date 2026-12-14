# Denoising Dirty Documents

[Results](../../BENCHMARKS.md#mle-bench) · [C82 protocol](tasks/documents-study-c82.json) · [Grouped errors](reports/documents-oof-c83.json) · [Source hashes](tasks/mle-documents-c82.json)

**Question.** Does a local model learn a correction it can use on different pages? The official [MLE-bench preparation](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/mlebench/competitions/denoising-dirty-documents/prepare.py) puts 115 images in training and 29 in test. The 115 training targets represent just 36 distinct clean pages. After freezing the predictions, the grader found that **all 29 test targets** also had a matching clean template in training. The test set contained 21 different templates.

## What the split changes

On training data alone, a nearest-neighbor diagnostic identified the clean template for 19/23, 23/23 and 23/23 random validation pages. In the last two splits this produced zero RMSE. Keeping all copies of an original together gave zero template matches and RMSE of 0.29085, 0.29403 and 0.29532. The two designs use different validation rows. This demonstrates sensitivity to the split and does not estimate a causal inflation factor for the trained CNN.

For a new dataset, look for a common source such as a patient, scene, original document, speaker or recording. Reserve that source as a unit across folds. A high-dimensional reference fingerprint can detect exact repetitions under a controlled protocol. Ordinary class labels should never stand in for source identities.

## C82 · Official local grader

We adapted [residual prediction](https://arxiv.org/abs/1608.03981) to a small network with five 3 × 3 convolutions. Each prediction uses local intensities. It receives no page identifier, coordinates or stored template. The analytic control estimates paper intensity with a weighted Gaussian filter. The context variant also supplies that background estimate to the network. Both learners receive the same initial weights, crop schedule and optimizer steps.

| Seed | Grouped analytic RMSE | Raw CNN | CNN + local background | Selected held RMSE | Insertion among 162 references |
| --- | ---: | ---: | ---: | ---: | ---: |
| 41 | 0.05428 | 0.02343 | 0.02359 | 0.02562 | 24 |
| 42 | 0.05224 | 0.02334 | 0.02585 | 0.02497 | 23 |
| 43 | 0.05261 | 0.02523 | 0.02526 | 0.02410 | 20 |

The raw model won on development each time. The three newly refitted models cleared the archive's silver reference threshold of 0.02609 and missed gold at 0.01794. The analytic control scored 0.05230. A second process reconstructed the four prediction vectors. All 5,789,880 pixels were graded with the pinned code and checked against independent squared errors. The nine CPU fits took 89.26 seconds on one machine. No Kaggle entry or medal was awarded. Treat the held score as conditional on template overlap. [C82 receipt](reports/mle-documents-c82.json)

All seven reference systems in the [same three-run panel](../../BENCHMARKS.md#seven-systems-on-the-same-six-task-ids) have lower median errors here. Their training budgets and use of repeated templates may differ. These figures come from the [upstream reports](https://github.com/openai/mle-bench/tree/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/runs). [Comparison hashes and individual scores](../release/documents-c82.json)

| System | Median RMSE |
| --- | ---: |
| MLE-STAR-Pro-1.5 | 0.00663 |
| MLEvolve | 0.00711 |
| MARS+ | 0.00792 |
| AIBuildAI | 0.01023 |
| Thesis | 0.01083 |
| R&D-Agent | 0.01135 |
| Famou-Agent 2.0 | 0.01717 |
| SuperML local pilot | 0.02497 |

## C83 · Unseen templates within the collection

We fixed the raw recipe and assigned each clean template to exactly one of five evaluation folds. Each fresh model trained with that fold's inputs and labels withheld from fitting. The worker could read its held inputs for prediction. The sandbox denied access to the corresponding clean targets, the official test data and the earlier run's models. The parent computed metrics after checking all five exports in separate processes.

| Fold | Analytic RMSE | Raw CNN RMSE |
| --- | ---: | ---: |
| 1 | 0.05377 | 0.02751 |
| 2 | 0.05382 | 0.02610 |
| 3 | 0.05578 | 0.02910 |
| 4 | 0.05022 | 0.02616 |
| 5 | 0.05438 | 0.02389 |
| **Global** | **0.05366** | **0.02660** |

Pool all 22,670,280 squared errors before taking the square root. A paired bootstrap of 36 whole templates gives an RMSE reduction of 0.02705 [0.02535, 0.02869]. The [receipt](reports/documents-oof-c83.json) stores each page's two sums of squared errors, pixel count and anonymous template index. The development process had seen this collection before the five-fold audit. Generalization to a different scanner, language or document collection remains unmeasured.

## Replay

Run from the checkout on macOS, with Python 3.12. Public archives contain the historical training images. The [original task](https://www.kaggle.com/c/denoising-dirty-documents/data) credits the dataset creators and UCI. Check the source terms before reuse. Only numerical summaries and checksums are included here.

```bash
python -m pip install -r ml_system/requirements-vision.txt py7zr==1.1.0 PyYAML==6.0.3 tqdm
root=$(mktemp -d)
rev=3f3a50b15ed3a7362562dd3153bae373dde8f4d5
git init -q "$root/upstream"
git -C "$root/upstream" fetch --depth=1 https://github.com/openai/mle-bench.git "$rev"
GIT_LFS_SKIP_SMUDGE=1 git -C "$root/upstream" checkout -q FETCH_HEAD
mkdir -p "$root/data/raw"
base=https://raw.githubusercontent.com/bagjongseon/Denoising-Dirty-Documents/bd587958afaf4f3603d10e927b6959904c781cc4
for f in train.zip train_cleaned.zip
do
  curl -fsSL "$base/$f" -o "$root/data/raw/$f"
done
curl -fsSL "https://media.githubusercontent.com/media/openai/mle-bench/$rev/mlebench/competitions/denoising-dirty-documents/leaderboard.csv" -o "$root/board.csv"
python -m benchmarks.campaign.documents_prepare "$root" "$root/upstream"
python -m benchmarks.campaign.documents_trial run "$root"
python -m benchmarks.campaign.documents_grade "$root" "$root/upstream"
python -m benchmarks.campaign.documents_oof "$root"
```

The drivers check archive and prepared CSV hashes, mask hidden data and disable networking during fitting and export. The grader pairs frozen vectors with the official template and calls the reference scorer in memory. A different CPU or library build can affect floating-point results. To check the published aggregates and source digests offline use `python -m rigorml benchmarks`.
