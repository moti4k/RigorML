"""Search for paired transformations on the fit split, then ablate both ingredients."""

from itertools import combinations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

# Domain analogies suggest tests. They do not establish the units or symmetries of any column.
OPS = {
    "contrast": ("(a-b)^2", "A common offset cancels. Sign and absolute level may matter."),
    "energy": ("a^2+b^2", "A rotation preserves energy. Orientation may carry the signal."),
    "coupling": ("a*b", "Pair polarity matters. An independent sign flip breaks the response."),
}
GAINS = {
    "local": ("1/(1+a^2+b^2)", "Pair amplitude drives saturation. Large values may be informative."),
    "global": ("1/(1+mean(z^2))", "The whole sample sets sensitivity. Unrelated features dilute it."),
}
REFERENCES = {
    "symmetry": "https://arxiv.org/abs/1905.11481",
    "gain control": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3273486/",
}
NAMES = ("linear", "boost", "numerator", "gain", "separate", "joint")


def parts(z, pair, op, gain):
    a, b = z[:, pair[0]], z[:, pair[1]]
    energy = a * a + b * b
    top = {"contrast": (a - b) ** 2, "energy": energy, "coupling": a * b}[op]
    bottom = energy if gain == "local" else np.mean(z * z, axis=1)
    return top, 1 / (1 + bottom)


def numeric(d):
    x = d.x.select_dtypes(include="number")
    if len(x.columns) < 2 or x.shape[1] != d.x.shape[1]:
        raise ValueError(
            "Discovery needs at least two numeric features. Use native forecasts for mixed inputs."
        )
    p = x.to_numpy(dtype=float)
    if np.max(np.abs(p), initial=0, where=np.isfinite(p)) > 1e30:
        raise ValueError("Rescale extreme numeric features")
    train = p[d.search]
    keep = np.isfinite(train).any(0)
    if keep.sum() < 2:
        raise ValueError("Need two observed training features")
    p = p[:, keep]
    med = np.nanmedian(p[d.search], axis=0)
    p = np.where(np.isfinite(p), p, med)
    scaler = StandardScaler().fit(p[d.search])
    z = np.clip(scaler.transform(p), -30.0, 30.0)
    return (
        z,
        x.columns[keep].tolist(),
        dict(median=med.tolist(), mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist()),
    )


def invent(z, targets, seed):
    """Both arrays are from search rows only. A supervised screen is not an effect estimate."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(len(z), min(len(z), 4096), replace=False))
    z = z[rows]
    y = targets[rows]
    y = (y - y.mean(0)) / (np.std(y, axis=0) + 1e-10)
    r = y - Ridge(alpha=1.0).fit(z, y).predict(z).reshape(y.shape)
    # Explore coordinates with residual curvature and reserve a random half for weak marginals.
    energy = z * z
    relevance = np.linalg.norm(energy.T @ r, axis=1)
    varying = np.flatnonzero(z.std(0) > 1e-9)
    if len(varying) < 2:
        raise ValueError("Need two varying search features")
    order = varying[np.argsort(-relevance[varying], kind="stable")]
    cols = np.sort(np.r_[order[:6], rng.permutation(order[6:])[:6]])
    spectrum = np.linalg.svd(z - z.mean(0), compute_uv=False) ** 2
    mass = spectrum[spectrum > 0] / spectrum.sum()
    profile = dict(
        sample=len(z),
        dimensions=z.shape[1],
        effective_rank=float(np.exp(-mass @ np.log(mass))),
        explained_top=float(mass.max()),
        numerical_rank=int((spectrum > spectrum[0] * 1e-12).sum()),
        screened_columns=cols.tolist(),
    )
    best = None
    n = 0
    for i, j in combinations(cols.tolist(), 2):
        for op in OPS:
            for gate in GAINS:
                if op == "energy" and gate == "local":
                    continue  # 1 - gain is redundant with gain
                if gate == "global" and z.shape[1] == 2 and op == "energy":
                    continue
                a, b = parts(z, (i, j), op, gate)
                f = a * b
                f -= f.mean()
                strength = float(np.linalg.norm(f @ r) / max(np.linalg.norm(f) * np.linalg.norm(r), 1e-12))
                if best is None or strength > best[0]:
                    best = strength, i, j, op, gate
                n += 1
    strength, i, j, op, gate = best
    return dict(
        **profile,
        screened=n,
        screen_alignment=strength,
        pair=[i, j],
        primitive=op,
        normalizer=gate,
        expression=f"{OPS[op][0]} * {GAINS[gate][0]}",
        risks=[OPS[op][1], GAINS[gate][1]],
        sources=REFERENCES,
        test="Does a joint feature beat the same model with both parts supplied separately?",
        scope="Standardized coordinates. Screening statistics use fit residuals only.",
    )


def compute(d, until):
    from time import monotonic

    z, cols, scale = numeric(d)
    f = invent(z[d.search], d.response[d.search], d.spec.seed)
    f.update(columns=cols, scaling=scale, operands=[cols[i] for i in f["pair"]])
    a, b = parts(z, f["pair"], f["primitive"], f["normalizer"])
    variants = dict(
        linear=z,
        boost=z,
        numerator=np.c_[z, a],
        gain=np.c_[z, b],
        separate=np.c_[z, a, b],
        joint=np.c_[z, a, b, a * b],
    )
    preds = {}
    train, query = d.search, np.r_[d.check, d.audit]
    for k, x in variants.items():
        if monotonic() > until:
            raise TimeoutError("Discovery search time exhausted before " + k)
        if k == "boost":
            cls = HistGradientBoostingClassifier if d.width > 1 else HistGradientBoostingRegressor
            model = cls(
                max_iter=70,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=d.spec.seed,
            )
        else:
            model = LogisticRegression(max_iter=600, C=1.0) if d.width > 1 else Ridge(alpha=1.0)
        s = StandardScaler().fit(x[train])
        model.fit(s.transform(x[train]), d.y[train])
        q = s.transform(x[query])
        preds[k] = model.predict_proba(q) if d.width > 1 else model.predict(q)[:, None]
    return preds, f
