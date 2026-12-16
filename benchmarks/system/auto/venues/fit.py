"""Fit the first two months only. Freeze all coefficients before reading later outcomes."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from . import prepare
from .prepare import ASSETS, MONTHS, VENUES, DELAYS, HERE, cache, h, v, seal

BURN = slice(h.TRIM, -h.TRIM)
N = h.DAY // 50
GRID = np.arange(N) * prepare.P
PERM = h.shuffle(h.DAY, 10)
ARMS = ("local", "cross", "delayed", "shuffled")


def versions():
    paths = [
        h.__file__,
        v.__file__,
        prepare.__file__,
        __file__,
        *(HERE / s for s in ("score.py", "PROTOCOL.md", "DETAILS.md", "files.sha256")),
    ]
    return {Path(f).name: seal.sha(f) for f in paths}


def features(a, b):
    # Strength and risk inputs. Peer delay is a real past state. Shuffle is offline only.
    own = a["x0"]
    peer = b["x0"]
    ok = np.isfinite(np.column_stack((own, peer, b["x500000"]))).all(axis=1)
    ok[:12] = False
    ok[-12:] = False
    return ok, dict(
        local=own,
        cross=np.column_stack((own, peer)),
        delayed=np.column_stack((own, b["x500000"])),
        shuffled=np.column_stack((own, peer[PERM[::50] // 50])),
    )


def two_sides(x):
    both = []
    for side in (-1, 1):
        a = x.copy()
        for i in range(0, x.shape[1], 9):
            a[:, i : i + 4] *= side
        both.append(np.column_stack((a, np.full(len(a), side))))
    return np.vstack(both)


def response(a, name, delay):
    return np.concatenate([a[f"{name}_{side}_{delay}"] for side in (-1, 1)])


def price_mask(a):
    return np.logical_and.reduce([a[f"ok{d}"] for d in DELAYS])


def design(x, model):
    z = (x - model["center"]) / model["scale"]
    # Imputation is needed for the off-clock falsifier only.
    return np.column_stack((np.ones(len(z)), np.nan_to_num(z).clip(-8, 8)))


def train(x, y, logit):
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    params = dict(
        center=center.tolist(), scale=np.where(scale > 1e-10, scale, 1.0).tolist()
    )
    z = design(x, params)
    if logit:
        lr = LogisticRegression(C=1.0, max_iter=500, tol=1e-8).fit(z[:, 1:], y)
        if lr.n_iter_.max() >= 500:
            raise RuntimeError("Clearance model did not converge")
        coef = np.r_[lr.intercept_, lr.coef_[0]]
    else:
        gram = z.T @ z + np.diag([0] + [100] * (z.shape[1] - 1))
        moment = z.T @ y
        coef = np.linalg.solve(gram, moment)
        params.update(gram=gram.tolist(), moment=moment.tolist())
    return dict(**params, coef=coef.tolist())


def predict(x, model, logit=False):
    pred = design(x, model) @ model["coef"]
    return expit(pred) if logit else pred


def rolling(x, model, y, ready, ok):
    # No outcome from the current hour is used inside it.
    gram, moment = np.array(model["gram"]), np.array(model["moment"])
    z = design(x, model)
    done = np.zeros(len(y), bool)
    result = np.empty(len(y))
    for hour in range(24):
        t = hour * 3600 * v.SECOND
        take = (GRID < t) & (ready < t) & ok & ~done
        gram += z[take].T @ z[take]
        moment += z[take].T @ y[take]
        done |= take
        query = (GRID >= t) & (GRID < t + 3600 * v.SECOND)
        result[query] = z[query] @ np.linalg.solve(gram, moment)
    return result


def read(root, month, asset, venue):
    alt = next(k for k in VENUES if k != venue)
    a, q = cache(root, month, asset, venue)
    b, _ = cache(root, month, asset, alt)
    return a, b, q


def estimate(root, asset, venue):
    fields = {k: [] for k in ("activity", "counts", "x", "y", "u", "z")}
    quality = {}
    for month in MONTHS[:2]:
        a, b, q = read(root, month, asset, venue)
        quality[str(month)] = q
        fields["activity"].append(np.column_stack((a["state"], b["state"]))[BURN])
        fields["counts"].append(a["counts"][BURN])
        ok, views = features(a, b)
        good = ok & price_mask(a)
        fields["x"].append(views["cross"][good])
        fields["y"].append(a[f"mid{DELAYS[0]}"][good])
        clearance = response(a, "y", DELAYS[0])
        eligible = np.tile(ok, 2) & np.isfinite(clearance)
        fields["u"].append(two_sides(views["cross"])[eligible])
        fields["z"].append(clearance[eligible])
    merged = {k: np.concatenate(rows) for k, rows in fields.items()}
    y, x = merged["counts"], merged["activity"]
    value = dict(constant=float(y.mean()), local=h.fit(x[:, :2], y), cross=h.fit(x, y))

    def fit_models(X, Y, logit):
        local = X[:, list(range(9)) + ([-1] if logit else [])]
        return dict(
            n=len(Y),
            rate=float(Y.mean()),
            local=train(local, Y, logit),
            cross=train(X, Y, logit),
        )

    return dict(
        quality=quality,
        activity=value,
        price=fit_models(merged["x"], merged["y"], False),
        clearance=fit_models(merged["u"], merged["z"], True),
    )


def fit_all(root):
    models = {}
    for asset in ASSETS:
        for venue in VENUES:
            models[asset + "-" + venue] = estimate(root, asset, venue)
    return dict(code=versions(), models=models)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("ticket", type=Path)
    args = cli.parse_args()
    print(seal.save(args.ticket, fit_all(args.root)))
