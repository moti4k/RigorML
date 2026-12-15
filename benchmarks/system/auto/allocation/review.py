"""Audit both archived policy decisions offline. Rerun after any change to selection logic."""

import json
from pathlib import Path
from math import ceil, isclose

from ml_system.auto import odds, seal
from .history import sources
from .choose import policies
from .grade import compare

HERE = Path(__file__).parent
PINS = {
    False: "56113d3f0aa8983e3254f7d6f53f7618b645d0ba615e42cc586d77abca70741a",
    True: "913d4e859e90ffa571a54ea23d8f133a07f93468f836d4cb3d1d7848b4eb9d20",
}


def review():
    blocks = json.loads(odds.CATALOG.read_bytes())
    if [x["receipt"] for x in blocks] != [digest for _, digest in sources()]:
        raise ValueError("Development receipt mismatch")
    rows = odds.corpus()
    odds.index(rows)
    seen = {r["family"].casefold() for r in rows}
    ledger = []
    for followup, pin in PINS.items():
        folder = HERE / "followup" if followup else HERE
        audit = seal.load(folder / "audit.json", pin)
        choices = seal.load(folder / "choices.json", audit["choices"])
        lock = seal.load(folder / "lock.json", choices["lock"])
        panel = seal.load(folder / "panel.json", lock["source"]["data"])
        if choices["source"]["history"] != seal.sha(odds.CATALOG):
            raise ValueError("Different historical outcomes")
        ids = set()
        for case, bid, row in zip(
            lock["cases"], choices["bids"], audit["rows"], strict=True
        ):
            family, seed = case["task"]
            name = f"{family}-{seed}"
            if family.casefold() in seen or family not in panel or name in ids:
                raise ValueError("Unexpected overlap or identity")
            ids.add(name)
            if (
                name != bid["id"]
                or name != row["id"]
                or row["task"] != family
                or row["seed"] != seed
                or bid["seconds"] != ceil(case["arms"]["quality"]["cpu"] * 1000)
            ):
                raise ValueError("Unmatched task or price")
            if row["event"] is not None and not isclose(
                row["brier"], (bid["utility"] - row["event"]) ** 2
            ):
                raise ValueError("Different calibration target")
        seen.update(k.casefold() for k in panel)
        cap = sum(i["seconds"] for i in choices["bids"]) // 2
        if cap != choices["budget_ms"] or choices["picks"] != policies(
            choices["bids"], cap, followup
        ):
            raise ValueError("Policy did not replay")
        result = compare(audit["rows"], choices)
        if result != audit["results"]:
            raise ValueError("Different audit outcome")
        candidate = "coverage" if followup else "history"
        ledger.append(
            dict(
                policy=candidate,
                tasks=len(panel),
                decision=result["decision"],
                contrasts=result["contrasts"],
                audit=pin,
                cpu_seconds=sum(
                    v["cpu"] for c in lock["cases"] for v in c["arms"].values()
                ),
            )
        )
    return dict(
        measurements=len(rows),
        rounds=ledger,
        recommendation="hold"
        if any(r["decision"] == "hold" for r in ledger)
        else "replicate",
    )


if __name__ == "__main__":
    print(json.dumps(review(), indent=2))
