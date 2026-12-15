"""Post-hoc order sensitivity check. The original decision rule stays fixed."""

import json
from pathlib import Path
import numpy as np
from ml_system.rank_audit import audit
from .study import SYMBOLS, YEARS, read, performance, signal


def review(panel):
    returns = panel[39:, :, 0] / panel[38:-1, :, 0] - 1
    result = {}
    for alpha in (2, 3):
        for mode in ("cross", "trailing"):
            score = signal(panel, mode, alpha)[36:-3]
            groups = ((str(i), zip(SYMBOLS, row)) for i, row in enumerate(score, 36))
            check = audit(groups, 3)
            orders = []
            for direction in (1, -1):
                permutation = np.arange(len(SYMBOLS))[::direction]
                indices = np.argsort(-score[:, permutation], axis=1, kind="stable")[
                    :, :3
                ]
                w = np.zeros_like(score)
                np.put_along_axis(w, permutation[indices], 1 / 3, axis=1)
                orders.append(w)
            if np.count_nonzero(orders[0] != orders[1]) != 2 * check["changed_slots"]:
                raise ValueError("Reversal did not match the analytical check")
            result[f"{alpha}_{mode}"] = dict(
                audit=check, net5=[performance(w, returns)["bps"]["5"] for w in orders]
            )
    return result


if __name__ == "__main__":
    records = json.loads(Path(__file__).with_name("files.json").read_bytes())
    months = {year: review(read(Path("raw"), records, year)) for year in YEARS}
    Path("order.json").write_text(json.dumps(months, indent=2, allow_nan=False) + "\n")
