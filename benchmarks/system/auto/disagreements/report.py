"""Read the public TRAIN choices and TEST counts, without importing candidate programs."""

import json
from pathlib import Path
import math
import numpy as np


def summarize(lock, result):
    rows = result["results"]
    if result["receipt"] != lock["receipt"] or rows.keys() != lock["choices"].keys():
        raise ValueError("Wrong training receipt or incomplete population")
    for name, row in rows.items():
        if row["choice"] != lock["choices"][name] or row["fits"] != 12:
            raise ValueError("Choice or budget mismatch")
        if not math.isfinite(row["cpu"]) or row["cpu"] < 0:
            raise ValueError("Invalid compute record")
        for panel in ("full", "fresh"):
            s = row[panel]
            c = s["correct"]
            if not 0 < s["n"] <= row["full"]["n"] or any(
                type(x) is not int or not 0 <= x <= s["n"]
                for x in [*c.values(), s["broken"], s["corrected"]]
            ):
                raise ValueError("Invalid counts")
            if c["history"] - c["winner"] != s["corrected"] - s["broken"]:
                raise ValueError("Invalid paired outcomes")
            if row["failures"]:
                if any(c.values()):
                    raise ValueError("Failure did not receive zero")
            elif row["choice"]["combined"]["switch"]:
                if c["history"] != c["majority"]:
                    raise ValueError("Expected majority")
            elif s["corrected"] or s["broken"]:
                raise ValueError("Unregistered change")
    output = {}
    for group, n in (("history", 15), ("follow", 5)):
        tasks = [r for r in rows.values() if r["group"] == group]
        if len(tasks) != n:
            raise ValueError("Unexpected group size")
        info = output[group] = dict(
            tasks=n,
            failures=sum(len(r["failures"]) for r in tasks),
            cpu=sum(r["cpu"] for r in tasks),
            switches=sum(
                bool(r["choice"] and r["choice"]["combined"]["switch"]) for r in tasks
            ),
        )
        for panel in ("full", "fresh"):
            values = {
                k: np.asarray([r[panel]["correct"][k] / r[panel]["n"] for r in tasks])
                for k in ("plain", "incumbent", "winner", "majority", "history")
            }
            view = info[panel] = dict(
                n=sum(r[panel]["n"] for r in tasks),
                accuracy={k: float(v.mean()) for k, v in values.items()},
            )
            for k in ("history", "majority"):
                delta = values[k] - values["winner"]
                draws = np.random.default_rng(7201).choice(delta, (10000, n)).mean(1)
                view[k] = dict(
                    delta=float(delta.mean()),
                    interval=np.quantile(draws, [0.025, 0.975]).tolist(),
                    wins=int((delta > 0).sum()),
                    ties=int((delta == 0).sum()),
                    losses=int((delta < 0).sum()),
                )
    return output


if __name__ == "__main__":
    root = Path(__file__).parent
    print(
        json.dumps(
            summarize(
                *(
                    json.loads((root / name).read_bytes())
                    for name in ("lock.json", "results.json")
                )
            ),
            indent=2,
        )
    )
