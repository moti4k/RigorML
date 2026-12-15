"""One independently authored learning recipe per condition, not 30 independent agent sessions."""

BRIEF = """Write one strong general ML solution for 30 real univariate time series classification tasks.
Each dataset has its own training and test files. The goal is the unweighted mean of classification accuracies.
Return two strings: 'method' (one sentence) and 'source' (Python including imports, no Markdown).
Define solve(task, X, y, Q) returning a finite 1D NumPy array of predicted labels from y, one per query.
task is the constant 'classification'. X and Q are dense numeric arrays of row-wise waveforms, same length
within task, 70 to 2000 time steps. y has float-coded classes. Tens to ~1300 training examples. No missing
values. Only X and y may be used for fitting or statistics. No other query rows may influence a prediction.
One deterministic script per arm with no task lookup, no files, no prints, no internet, no introspection,
no subprocesses or dynamic execution. numpy scipy sklearn 1.7 on Python 3.12. Single CPU, 15 CPU seconds
including imports, 3 GiB; keep computation bounded even for long sequences. Aim for under 42 lines.
No tools, no external context. You have one attempt. Do not output an explanation in code."""
POLICY = """Use one shared anonymous brief per author, with a different intervention for each condition.
No author receives the task names or any check labels. All work at equal response caps and on the same
official archive partitions. Lock code before grading. Report accuracy and runtime per task, failure scores
zero. Primary contrast evidence vs plain. Other contrasts descriptive. Group cricket axes and all six
phalanx variants in a separate family analysis. Fixed seed in submitted code, no cross-task updates."""
LIMITS = dict(
    calls=1, timeout=155, model="gpt-6.3-astra", effort="low", gross_tokens=24000
)
