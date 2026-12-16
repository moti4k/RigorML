"""Recompute the aggregate claims and the direction of each falsifier from public results."""

from pathlib import Path
import json
from math import isclose
from ml_system.auto import seal
from . import fit, score
from .prepare import ASSETS, VENUES, DELAYS, HERE


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def check(folder):
    scored = json.loads((folder / "scored.json").read_bytes())
    ticket = seal.load(folder / "lock.json", scored["ticket"])
    require(ticket["code"] == fit.versions(), "Different fit or evaluator")
    panel = scored["panels"]
    require(
        set(panel)
        == {f"{m}-{a}-{v}" for m in (11, 12) for a in ASSETS for v in VENUES},
        "Unexpected or missing panel",
    )
    clocks = json.loads((folder / "clocks.json").read_bytes())
    rates = json.loads((folder / "rates.json").read_bytes())
    for study in (clocks, rates):
        for name, digest in study["code"].items():
            path = HERE / name
            if name == "clocks.json":
                path = folder / name
            if not path.is_file():
                path = Path(seal.__file__).parent / name
            require(seal.sha(path) == digest, "Changed file " + name)
    for k, b in panel.items():
        a = b["activity"]
        m, asset, place = k.split("-", 2)
        y = clocks["panels"][asset][place]["arrival"]["tests"][int(m) - 11]
        require(
            a["groups"] == y["groups"]
            and isclose(
                a["scores"]["cross"] - a["scores"]["local"],
                y["difference"],
                abs_tol=1e-8,
            ),
            "Inconsistent activity",
        )
        p = b["price"]
        require(p["n"] + p["unresolved"] == p["eligible"], "Unpaired prices")
        for d in map(str, DELAYS):
            c = b[d]
            require(
                c["known"] + c["unresolved"] == c["attempts"] == 2 * p["eligible"],
                "Unpaired queue",
            )
            require(
                c["unresolved"] == c["early_censor"] + c["arrival_missing"],
                "Censor count",
            )
            require(
                c["hits"] <= c["alone"] <= c["known"]
                and c["hits"] + c["changed"] <= c["known"],
                "Queue nesting",
            )
            require(
                sum(r["cleared"] for r in c["sides"].values()) == c["hits"],
                "Clearance count",
            )
            for r in c["sides"].values():
                for point in r["survival"]:
                    require(
                        isclose(
                            sum(point[n] for n in ("alive", "changed", "clear")), 1.0
                        ),
                        "Incidence mass",
                    )
            for pred in p["scores"].values():
                cost = pred[d]
                amount = pred["active"] / p["n"]
                require(
                    isclose(cost["gross"] - amount, cost["net"], abs_tol=1e-10)
                    and isclose(
                        cost["net"] - 3 * amount, cost["stress"], abs_tol=1e-10
                    ),
                    "Fees",
                )
    recorded = scored["summary"]
    for k, v in score.summary(panel).items():
        require(recorded[k] == v, "Summary rewrite")
    require(
        set(rates["panels"]) == {*ASSETS, "SOLUSDT", "XRPUSDT"}, "Missing rate control"
    )
    require(set(clocks["panels"]) == {*ASSETS, "SOLUSDT"}, "Missing clock control")
    for asset, venues in rates["panels"].items():
        for venue in VENUES:
            records = venues[venue]["tests"]
            require(len(records) == 2, "Missing test day")
            for j, r in enumerate(records):
                require(
                    isclose(r["full"], r["rate"] + r["timing"], abs_tol=1e-9),
                    "Likelihood reconciliation",
                )
                if asset in clocks["panels"]:
                    peer = clocks["panels"][asset][venue]["arrival"]["tests"][j]
                    require(
                        isclose(peer["difference"], r["full"], abs_tol=1e-9),
                        "Changed test day",
                    )
    return dict(
        panels=len(panel),
        bins=sum(b["activity"]["bins"] for b in panel.values()),
        prices=sum(b["price"]["n"] for b in panel.values()),
        active=sum(b["price"]["scores"]["cross"]["active"] for b in panel.values()),
        orders=sum(b["250000"]["attempts"] for b in panel.values()),
        december_bybit_timing_losses=sum(
            d["bybit"]["tests"][1]["timing"] < 0 for d in rates["panels"].values()
        ),
    )


if __name__ == "__main__":
    print(json.dumps(check(HERE), sort_keys=True))
