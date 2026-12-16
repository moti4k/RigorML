"""Reconcile paired denominators, volume thresholds and modeled crossing costs."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from . import fit
from .prepare import ASSETS, MONTHS, VENUES, DELAYS, h, v, seal


def activity(a, b, params):
    y = a["counts"][fit.BURN]
    own = a["state"][fit.BURN]
    peer = b["state"]
    avg = np.mean(y)
    result = dict(
        bins=len(y),
        groups=int(y.sum()),
        zeros=int((y == 0).sum()),
        fano=float(y.var() / avg),
    )
    ll = {
        "constant": h.score(y, np.full(len(y), params["constant"])),
        "local": h.score(y, h.predict(params["local"], own)),
    }
    for key, states in (
        ("cross", peer),
        ("delayed", np.roll(peer, 5, axis=0)),
        ("shuffled", peer[fit.PERM]),
    ):
        p = h.predict(params["cross"], np.column_stack((own, states[fit.BURN])))
        ll[key] = h.score(y, p)
    hour = np.arange(h.DAY)[fit.BURN] // 36000

    def hourly(z):
        return (np.bincount(hour, weights=z) / np.bincount(hour)).tolist()

    result.update(
        scores={k: float(z.mean()) for k, z in ll.items()},
        hourly_counts=hourly(y),
        hourly_cross_minus_local=hourly(ll["cross"] - ll["local"]),
    )
    return result


def price(a, views, ok, params):
    good = ok & fit.price_mask(a)
    y = a[f"mid{DELAYS[0]}"]
    pred = {
        k: fit.predict(x, params["local" if k == "local" else "cross"])
        for k, x in views.items()
    }
    for key in ("local", "cross"):
        pred[key + "_online"] = fit.rolling(
            views[key], params[key], y, a["ready"], good
        )
    scores = {}
    for k, out in pred.items():
        side = np.where(abs(out[good]) > 1, np.sign(out[good]), 0.0)
        scores[k] = dict(
            mse=float(np.mean((out[good] - y[good]) ** 2)),
            correlation=float(np.corrcoef(out[good], y[good])[0, 1]),
            active=int(np.count_nonzero(side)),
        )
        for delay in DELAYS:
            gross = np.where(
                side > 0,
                a[f"long{delay}"][good],
                np.where(side < 0, a[f"short{delay}"][good], 0.0),
            )
            scores[k][str(delay)] = dict(
                mid=float(np.mean(side * a[f"mid{delay}"][good])),
                gross=float(gross.mean()),
                net=float(np.mean(gross - abs(side))),
                stress=float(np.mean(gross - 4 * abs(side))),
            )
    return dict(
        eligible=int(ok.sum()),
        n=int(good.sum()),
        unresolved=int((ok & ~good).sum()),
        zero_mse=float(np.mean(y[good] ** 2)),
        scores=scores,
    )


def passive(a, views, ok, params, delay):
    eligible = np.tile(ok, 2)
    y, time, status, alone, mark = [
        fit.response(a, key, delay)[eligible]
        for key in ("y", "time", "status", "alone", "mark")
    ]
    known = np.isfinite(y)
    predictions = {
        k: fit.predict(
            fit.two_sides(x)[eligible],
            params["local" if k == "local" else "cross"],
            True,
        )
        for k, x in views.items()
    }
    predictions["constant"] = np.full(len(y), params["rate"])
    scores = {
        k: dict(
            brier=float(np.mean((p[known] - y[known]) ** 2)),
            rate=float(p[known].mean()),
        )
        for k, p in predictions.items()
    }

    def marks(mask):
        z = mark[mask & np.isfinite(mark)]
        return dict(n=len(z), mid=float(z.mean()) if len(z) else None)

    arms = {}
    for name, sl in (("ask", slice(0, len(y) // 2)), ("bid", slice(len(y) // 2, None))):
        arms[name] = dict(
            attempts=len(y[sl]),
            cleared=int((y[sl] == 1).sum()),
            changed=int((status[sl] == 2).sum()),
            survival=v.competing(time[sl], status[sl], [0, 250000, 500000, 1000000]),
        )
    return dict(
        attempts=len(y),
        arrival_missing=int((status < 0).sum()),
        unresolved=int((~known).sum()),
        known=int(known.sum()),
        early_censor=int(((status == 0) & ~known).sum()),
        alone=int((alone[known] == 1).sum()),
        changed=int((status == 2).sum()),
        hits=int((y == 1).sum()),
        moves_after_clearance=marks(y == 1),
        moves_other=marks(y == 0),
        sides=arms,
        scores=scores,
    )


def summary(rows):
    vals = list(rows.values())

    def aggregate(get):
        return {k: float(np.mean([get(row, k) for row in vals])) for k in fit.ARMS}

    def beats(get):
        return {
            key: sum(get(row, "cross") > get(row, key) for row in vals)
            for key in ("local", "delayed", "shuffled")
        }

    def counts(row, k):
        return row["activity"]["scores"][k]

    def loss(row, k):
        return row["price"]["scores"][k]["mse"]

    out = dict(
        panel_count=len(vals),
        activity_log_score=aggregate(counts),
        activity_wins=beats(counts),
        price_mse=aggregate(loss),
        price_wins=beats(lambda r, k: -loss(r, k)),
    )
    for d in map(str, DELAYS):

        def risk(row, k):
            return row[d]["scores"][k]["brier"]

        def cost(r, k):
            return r["price"]["scores"][k][d]

        out[d] = dict(
            clearance_brier=aggregate(risk),
            clearance_wins=beats(lambda r, k: -risk(r, k)),
            net=aggregate(lambda r, k: cost(r, k)["net"]),
            stress=aggregate(lambda r, k: cost(r, k)["stress"]),
            positive_stress=sum(cost(row, "cross")["stress"] > 0 for row in vals),
        )
    return out


def evaluate(root, ticket, receipt):
    model = seal.load(ticket, receipt)
    if model["code"] != fit.versions():
        raise ValueError("Code or panel changed since lock")
    rows = {}
    for m in MONTHS[2:]:
        for asset in ASSETS:
            for venue in VENUES:
                key = asset + "-" + venue
                params = model["models"][key]
                a, b, q = fit.read(root, m, asset, venue)
                ok, views = fit.features(a, b)
                row = dict(
                    quality=q,
                    activity=activity(a, b, params["activity"]),
                    price=price(a, views, ok, params["price"]),
                )
                for d in DELAYS:
                    row[str(d)] = passive(a, views, ok, params["clearance"], d)
                rows[str(m) + "-" + key] = row
    return dict(ticket=receipt, summary=summary(rows), panels=rows)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "ticket", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--expect", required=True)
    args = cli.parse_args()
    print(seal.save(args.output, evaluate(args.root, args.ticket, args.expect)))
