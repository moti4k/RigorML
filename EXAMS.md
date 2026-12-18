# Preparing a blind numerical benchmark

[Русский](EXAMS.ru.md) · [Research guide](RESEARCH.md) · [Executable tests](benchmarks/system/tests/test_exam.py)

A coordinator prepares the files. A separate solver sees only `packet/`. A judge receives frozen predictions after the final submission from every participant. The example uses artificial data and makes no network requests.

From an installed checkout run `python -m unittest benchmarks.system.tests.test_exam`. To create a small case in a fresh directory, run the following Python code.

```python
from hashlib import sha256
from pathlib import Path
import secrets
import pandas as pd
from ml_system.arena.exam import pack, panel, verify

frame = pd.DataFrame({"value": range(6), "outcome": [0, 1, 0, 1, 0, 1]})
digest = sha256(frame.to_csv(index=False).encode()).hexdigest()
spec = dict(
    family="artificial", source="generated in memory", license="example",
    source_sha256=digest, payload_sha256=[digest], difficulty="smoke test",
    brief="Estimate the probability of each numeric class.",
    constraint="One CPU, no network", unit="site", metric="log_loss", margin=0.005,
)
root = Path("private-example")
pin = pack(root, frame=frame, target="outcome", held=[False]*4 + [True]*2,
           units=["a", "a", "b", "b", "c", "c"], split="group",
           spec=spec, secret=secrets.token_bytes(32))
print(pin, panel([(root, pin)]))
print(verify(root, pin)["queries"])
```

Store both receipts outside the exercise and use a private random key per case. For real data compute the archive hash and a digest for every raw data member before transforming it. Record the transformation code, source rights, aliases, data availability, thresholds, costs and replacement rules. Check all cases together with `panel` before distributing any. The check uses declared family names and byte digests. Audit renamed, reformatted and near-duplicate data separately. The coordinator remains responsible for target proxies, overlapping windows, chronology, class definitions and rights.

For time splits pass aligned integer `decision_time` and `label_time` arrays on the same clock. Every training label must be available strictly before the first held decision. Comparison units must be disjoint across the split. Choose a unit that reflects the estimand, such as a future day for a fixed-origin forecast. Inspect ties in timestamps and delays. Include only features known at the allowed prediction time.

Mount only `packet/` read-only in a clean process with no network or access to the project, credentials, other participants or parent directory. Use a separate output directory. File permissions alone do not isolate processes sharing an account. Set compute limits in the runner. This module packages and verifies files. It does not enforce isolation, limits or a reveal schedule.

The solver reads `task.json` and `train.csv` with the encoded `answer`. Return a UTF-8 CSV using the exact `output` header and one row per query `token` in any order. Never use tokens as predictors. For log loss, `p0` corresponds to encoded class 0, and so on. Probabilities must be finite, in [0, 1] and sum to one within 1e-8. For regression provide a finite `prediction`. Lock each file and its hash before releasing results.

Verify without scoring with `python -m ml_system.arena.exam private-example --expect PIN`. Only in the judge process, call `grade(root, pin, predictions_path)` from the same module. It computes the mean loss within each unit and then across units. RMSE takes the square root after aggregation. Log loss floors the probability of the true class at 1e-15. All metrics are minimized. The caller applies the preregistered practical tie margin and reports failed deliveries separately. Preserve the evaluator revision with the receipt.
