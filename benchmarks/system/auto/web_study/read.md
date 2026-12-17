# Human-readable comparison before grading

Keep standardized logistic regression and random forest. Replace nearest neighbors with a standardized radial SVM. All settings are fixed by the [protocol](protocol.md).

[Delgado et al.](https://jmlr.org/papers/v15/delgado14a.html) report strong random forest and Gaussian kernel SVM results across UCI-like problems. [Wainberg et al.](https://jmlr.org/papers/v17/15-374.html) challenge the evaluation design, including omitted errors and the absence of an independent test. Treat both model families as candidates. [Grinsztajn et al.](https://papers.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html) motivate keeping trees, especially on heterogeneous numerical features. Their medium-sized study does not settle a small-data comparison.

The mechanism is a smooth nonlinear decision surface with distances standardized within the fit. It may help when many dimensions carry signal but can fail with irrelevant inputs or abrupt thresholds. The matched swap may improve the held balanced accuracy if inner selection can identify favorable cases. Count every regression, including cases where the omitted neighbor rule was useful. These sources informed this arm through manual web reading. Literature involving some of these historical tasks is a potential source of prior exposure.
